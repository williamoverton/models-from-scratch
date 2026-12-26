"""Continue a frozen THINK assistant on two scored updates per old rehearsal update.

uv run --locked python scripts/waltzer_assistant/distill_train.py "$parent" "$cache" distill-pilot --steps 15
Repeat with a separate run and --kd-weight 0 for the identical hard-label control.
"""

import argparse
import json
from functools import partial
from itertools import batched
from math import isfinite
from pathlib import Path

import distill_eval
import posttrain
import torch
from cf_plan import completion, prefix
from distill_alignment import divergence
from distill_data import exclusions, open_cache
from focus_plan import replay
from lesson_plan import BATCH
from model_tokenizer import Tokenizer
from shared._checkpoint_io import lock_run
from shared.precision import autocast
from tool_calling.batching import IGNORE_TARGET, Record, pack_batch
from tool_calling.prepare_data import _sha256
from tool_calling.settings import MICROBATCH_TOKENS
from tool_calling.tool_base import ToolBase

REHEARSAL = ('route-shuffle', 'focus-tool-direct')


class Distillation:
    """Mix native assistant CE and bounded distribution matching on the same forward pass."""

    def __init__(self, tokenizer, batch, weight):
        self.ordinary = len(tokenizer.vocabulary)
        self.eod = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
        self.weight = weight
        self.metrics = {}
        if weight:
            self.first, self.last = batch['ranges'].to('cuda').unbind()
            self.ids = batch['ids'].to('cuda', dtype=torch.long)
            self.mass = batch['mass'].to('cuda')
            self.trust = batch['trust'].to('cuda')

    def backward(self, model, scaler, inputs, targets):
        """Select only supervised states; earlier history remains visible to the causal copy head."""
        if inputs.numel() > MICROBATCH_TOKENS:
            raise ValueError('Scored batch exceeds the research token budget')
        active = (targets != IGNORE_TARGET).nonzero(as_tuple=True)
        labels = targets[active]
        with autocast():
            scores = model.scores(inputs, model.hidden(inputs), active)
        hard = torch.nn.functional.cross_entropy(scores, labels)
        loss = hard
        terms = {'seed_ce': hard}
        if self.weight:
            soft = divergence(scores, labels, self.first, self.last, self.ids, self.mass, self.ordinary, self.eod)
            weighted = (self.trust * soft).mean()
            loss = hard + self.weight * weighted
            terms.update(jsd=soft.mean(), weighted_jsd=weighted, trust=self.trust.mean())
        scaler.scale(loss).backward()
        values = torch.stack([loss, *terms.values()]).detach().tolist()
        self.metrics = dict(zip(terms, values[1:], strict=True))
        return values[0]


def _scored(cache, manifest, skip):
    """Seek by successful scored batches, not by presentations or optimizer retries."""
    for i, part in enumerate(manifest['parts']):
        count = part['rows'] // BATCH
        if skip >= count:
            skip -= count
            continue
        batches = posttrain._state(cache / f'part-{i:05d}.pt')
        if len(batches) != count:
            raise ValueError('Unexpected number of cached batches')
        yield from batches[skip:]
        skip = 0


def _schedule(position, _model, *, lab, tokenizer, excluded, cache, manifest, steps, weight):
    """Two matched seed batches then one alternating tool/reasoning review. One pass only."""
    reviews = position // 3
    scored = _scored(cache, manifest, position - reviews)
    old = []
    for i, source in enumerate(REHEARSAL):
        used = (reviews + 1 - i) // 2
        needed = (steps // 3 + 1 - i) // 2
        old.append(replay(lab, tokenizer, excluded, source, used, needed - used))
    for step in range(position + 1, steps + 1):
        if step % 3:
            batch = next(scored)
            yield step, 'seed', batch['rows'], Distillation(tokenizer, batch, weight)
        else:
            family, rows = next(old[(step // 3 - 1) % 2])
            yield step, 'review_' + family, rows, None


def _dev_batches(tokenizer):
    """A small fixed diagnostic on reference histories. Use distill_eval for actual dialogue accuracy."""
    records = []
    for family, pairs in distill_eval.panel(4).items():
        for pair in pairs:
            for chat in pair:
                history = []
                for question, answer in chat:
                    history.append({'role': 'user', 'content': question})
                    prompt = prefix(tokenizer, {'tools': [], 'messages': history})
                    history.append({'role': 'assistant', 'content': answer})
                    target = completion(tokenizer, history[-1])
                    mask = [False] * len(prompt) + [True] * len(target)
                    records.append(Record(torch.tensor(prompt + target), torch.tensor(mask), family))
    return [pack_batch(list(group), torch.device('cuda')) for group in batched(records, BATCH)]


@torch.inference_mode()
def _evaluate(model, batches):
    """Report direct-answer token NLL before training and at each save, never use it as a stop rule."""
    model.eval()
    total = torch.zeros((), device='cuda')
    count = torch.zeros((), device='cuda', dtype=torch.long)
    with autocast():
        for inputs, targets in batches:
            total += model.loss(inputs, targets, reduction='sum', sparse_targets=True)
            count += (targets != IGNORE_TARGET).sum()
    model.train()
    nll = (total / count).item()
    if not isfinite(nll):
        raise FloatingPointError('Non-finite development NLL')
    return {'dev_direct_nll': nll}


def train(parent, cache, run, steps, rate, weight, save_every):
    """Require a compatible complete parent, separate run and frozen training sources."""
    lab = parent.parents[1]
    if not parent.name.startswith('step-') or parent.suffix != '.pt' or parent.parent == run:
        raise ValueError('Use a frozen step-N.pt parent and a separate child directory')
    if (not isfinite(weight) or weight < 0 or not isfinite(rate) or rate <= 0 or save_every <= 0):
        raise ValueError('Require a nonnegative KD weight and positive rate and save interval')
    base = ToolBase.load(lab / 'base')
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    excluded = exclusions(lab, tokenizer)
    manifest, digest = open_cache(cache, lab, tokenizer, excluded)
    count = manifest['source']['rows'] // BATCH
    if not 0 < steps <= count + count // 2:
        raise ValueError(f'Choose 1..{count + count // 2} successful updates for this cache')
    reviews = {}
    for i, source in enumerate(REHEARSAL):
        path = lab / f'{source}.jsonl'
        info = json.loads(path.with_suffix('.json').read_bytes())
        if (_sha256(path) != info['sha256'] or info['tokenizer'] != base.tokenizer_sha256
                or (steps // 3 + 1 - i) // 2 > sum(c['updates'] for c in info['counts'].values())):
            raise ValueError(f'Incompatible or insufficient rehearsal source {source}')
        reviews[source] = info['sha256']
    identity = {'cache': digest, 'kd_weight': weight, 'review': reviews, 'schedule': 'two-seeds-one-review-v1',
                'config': _sha256(base.directory / 'config.json')}
    source = partial(_schedule, lab=lab, tokenizer=tokenizer, excluded=excluded, cache=cache,
                     manifest=manifest, steps=steps, weight=weight)
    evaluate = partial(_evaluate, batches=_dev_batches(tokenizer))
    posttrain.train_batches(base, steps, parent, run, rate, save_every, identity, source, evaluate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parent', type=Path)
    parser.add_argument('cache', type=Path)
    parser.add_argument('run', help='New directory name under the parent lab')
    parser.add_argument('--steps', type=int, required=True, help='Total updates in this child, including review')
    parser.add_argument('--kd-weight', type=float, default=2., help='CE + weight × JS, or 0 for CE only')
    parser.add_argument('--rate', type=float, default=5e-6)
    parser.add_argument('--save-every', type=int, default=500)
    args = parser.parse_args()
    work = args.parent.parents[1] / args.run
    if not args.run.startswith('distill-') or work.name != args.run or work.is_symlink():
        parser.error('Choose a directory name starting with distill-, without slashes or symlinks')
    work.mkdir(exist_ok=True)
    with lock_run(work):
        if not (work / 'latest.pt').exists() and any(p.name != 'progress.jsonl' for p in work.iterdir()):
            raise ValueError('Refusing to reuse a nonempty directory without a matching checkpoint')
        train(args.parent, args.cache, work, args.steps, args.rate, args.kd_weight, args.save_every)
