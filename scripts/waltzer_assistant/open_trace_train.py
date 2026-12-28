"""Train a separate assistant on complete public reasoning demonstrations and replay.

uv run --locked python scripts/waltzer_assistant/open_trace_train.py PARENT ROOT COURSE RUN \
    --phase short --steps 10000 --rate 1e-5
"""

import argparse
import json
import signal
from array import array
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
from itertools import islice
from math import isfinite
from pathlib import Path
from random import Random
from threading import Event
from time import time

import posttrain
import torch
from cf_plan import completion, lesson, prefix
from conversation_student import _hidden
from model_tokenizer import Tokenizer
from open_trace_pack import MIX, encode
from shared._checkpoint_io import lock_run
from shared.precision import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.settings import MICROBATCH_TOKENS
from tool_calling.tool_base import ToolBase
from tool_rl_episode import decisions, split_rows
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Pool:
    """Index one frozen plan in memory, leaving the variable-length token rows on disk."""

    def __init__(self, path, stack, tokenizer_hash):
        info = json.loads(path.with_suffix('.json').read_bytes())
        self.stream = stack.enter_context(path.open('rb'))
        self.offsets = array('Q')
        digest = sha256()
        offset = 0
        for line in self.stream:
            digest.update(line)
            self.offsets.append(offset)
            offset += len(line)
        self.digest = digest.hexdigest()
        if not self.offsets or self.digest != info['sha256'] or info['tokenizer'] != tokenizer_hash:
            raise ValueError(f'Empty or changed trace plan: {path}')
        Random(281226).shuffle(self.offsets)

    def draw(self, index):
        """Cycle independently, so a smaller source cannot exhaust the whole mixture."""
        self.stream.seek(self.offsets[index % len(self.offsets)])
        name, (row,) = json.loads(self.stream.readline())
        return name, row


def trace_losses(model, inputs, targets, start):
    """Return ordinary per-token CE, checkpointing long examples without cutting the prefix."""
    if inputs.size(1) <= MICROBATCH_TOKENS:
        return model.loss(inputs, targets, reduction='none', sparse_targets=True)[0, start:]

    def project(vectors, labels):
        """Recompute only this vocabulary tile in the backward pass."""
        logits = model.prediction(vectors, model.embeddings.token_embedding.weight)
        return F.cross_entropy(logits, labels, reduction='none')

    # The copy head needs all earlier states, but only the assistant needs vocabulary logits.
    states = model.final_norm(_hidden(model, inputs))
    tiles = zip(states[0, start:].split(512), targets[0, start:].split(512), strict=True)
    selected = torch.cat([checkpoint(project, x, y, use_reentrant=False) for x, y in tiles])
    nll = F.pad(selected, (start, 0))[None]
    return model.pointer.loss(inputs, states, nll, targets, 'none')[0, start:]


class Trace:
    """Observe the markers independently, without reweighting any label."""

    def __init__(self, row, controls):
        self.start = row['loss_mask'].index(True) - 1
        self.close = row['tokens'].index(controls['<END_THINK>']) - self.start - 1
        self.metrics = {}

    def backward(self, model, scaler, inputs, targets):
        """Optimise one assistant decision, including every thought piece and both stops."""
        with autocast():
            losses = trace_losses(model, inputs, targets, self.start)
            loss = losses.mean()
        scaler.scale(loss).backward()
        values = losses.detach()
        total, opening, closing, action, stop = torch.stack((loss.detach(), values[0], values[self.close],
                                                            values[self.close + 1:].mean(), values[-1])).tolist()
        self.metrics = {'open_nll': opening, 'close_nll': closing, 'action_ce': action, 'stop_nll': stop,
                        'thinking_tokens': self.close - 1, 'supervised_tokens': len(values),
                        'input_tokens': inputs.size(1)}
        return total


@torch.inference_mode()
def probe(model, examples, tokenizer):
    """Measure boundary rank on supplied unseen prefixes, separately from actual generation."""
    totals = []
    ordinary = len(tokenizer.vocabulary)
    for row, size in examples:
        tokens = torch.tensor(row['tokens'], device='cuda')
        start = row['loss_mask'].index(True) - 1
        close = start + size + 1
        positions = torch.tensor([start, close - 1, close, close + 1, len(tokens) - 2], device='cuda')
        inputs = tokens[:-1][None]
        with autocast():
            logits = model.scores(inputs, model.hidden(inputs), (torch.zeros_like(positions), positions)).float()
        labels = tokens[positions + 1]
        nll = F.cross_entropy(logits, labels, reduction='none')
        # During THINK only ordinary pieces and END_THINK can be sampled.
        endings = logits[1:3, labels[2]]
        top = ((logits[1:3, :ordinary] > endings[:, None]).sum(1) < 50).float()
        totals.append(torch.stack((nll[0], nll[2], nll[3], nll[4], top[0], top[1])))
    keys = ('dev_open_nll', 'dev_close_nll', 'dev_after_nll', 'dev_stop_nll', 'dev_early_top50', 'dev_close_top50')
    return dict(zip(keys, torch.stack(totals).mean(0).tolist(), strict=True))


def draws(block):
    """Assign a stable per-source cursor to each position of a shuffled twenty-update block."""
    mix = {**MIX, 'review': 1, 'direct': 1}
    order = list(Counter(mix).elements())
    Random(281226 + block).shuffle(order)
    seen = Counter()
    for name in order:
        yield name, block * mix[name] + seen[name]
        seen[name] += 1


def train(args, stack, stop):
    """Resume the next draw from successful updates, never from a partially consumed iterator."""
    lab = args.parent.parents[1]
    base = ToolBase.load(lab / 'base')
    tokenizer = Tokenizer.load(base.directory / 'tokenizer.json')
    review = split_rows(args.course, 'replay', base.tokenizer_sha256)
    direct = split_rows(args.course, 'train', base.tokenizer_sha256)
    pools = {}
    dev = []
    for name in MIX:
        path = lab / f'{args.root.name}-{args.phase}-{name}.jsonl'
        pools[name] = Pool(path, stack, base.tokenizer_sha256)
        with (args.root / f'{name}-dev.jsonl').open() as panel:
            dev.extend(encode(tokenizer, json.loads(line)) for line in islice(panel, 4))
    identity = {'open_traces': {k: v.digest for k, v in pools.items()}, 'phase': args.phase,
                'course': _sha256(args.course / 'manifest.json'), 'start_block': args.start_block,
                'code': {name: _sha256(Path(__file__).with_name(name + '.py')) for name in
                         ('open_trace_train', 'open_trace_pack', 'posttrain', 'conversation_student')}}

    def batches(position, _model):
        """Mix demonstrations, ordinary tool decisions and prior reading/dialogue/logic examples."""
        while position < args.steps:
            block, offset = divmod(position, 20)
            for source, index in islice(draws(block + args.start_block), offset, None):
                objective = None
                if source == 'review':
                    row = review[index % len(review)]
                    family = 'review_' + row['family']
                elif source == 'direct':
                    case = direct[index % len(direct)]
                    choices = decisions(case)
                    turn = choices[0] if index % 2 == 0 else Random(index).choice(choices[1:])
                    history = {'tools': case['tools'], 'messages': case['messages'][:turn]}
                    row = lesson(prefix(tokenizer, history), completion(tokenizer, case['messages'][turn]))
                    family = 'direct'
                else:
                    family, row = pools[source].draw(index)
                    objective = Trace(row, tokenizer.control_token_ids)
                position += 1
                yield position, family, [row], objective

    posttrain.train_batches(base, args.steps, args.parent, args.run, args.rate, args.save_every,
                            identity, batches, lambda model: probe(model, dev, tokenizer), stop=stop, batch_size=1)


def main():
    """Allow a timed session or manual interruption, keeping the optimizer and next draw together."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'root', 'course', 'run'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--phase', choices=('short', 'mixed'), required=True)
    parser.add_argument('--steps', type=int, required=True, help='Cumulative successful updates in this child')
    parser.add_argument('--start-block', type=int, default=0, help='Skip whole mixture blocks when forking')
    parser.add_argument('--rate', type=float, default=1e-5)
    parser.add_argument('--save-every', type=int, default=2500)
    parser.add_argument('--until', type=datetime.fromisoformat, help='Optional absolute session end, including UTC offset')
    args = parser.parse_args()
    if (args.steps < 1 or args.save_every < 1 or args.start_block < 0
            or not isfinite(args.rate) or args.rate <= 0):
        parser.error('Invalid update, rate or checkpoint settings')
    if (not args.parent.match('step-*.pt') or args.run.is_symlink()
            or args.run.resolve().parent != args.parent.resolve().parents[1]
            or args.run.resolve() == args.parent.resolve().parent):
        parser.error('Use a frozen parent and a separate child directory in its lab')
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM):
        signal.signal(sig, lambda *_: stop.set())
    if args.until:
        if not args.until.tzinfo or args.until.timestamp() <= time():
            parser.error('Choose a future end time with a UTC offset')
        signal.setitimer(signal.ITIMER_REAL, args.until.timestamp() - time())
    args.run.mkdir(exist_ok=True)
    with lock_run(args.run), ExitStack() as stack:
        latest = args.run / 'latest.pt'
        if not latest.exists() and any(p.name != 'progress.jsonl' and not p.name.startswith('.latest.pt.')
                                      for p in args.run.iterdir()):
            parser.error('Refusing to overwrite an existing directory without a checkpoint')
        train(args, stack, stop)
        if stop.is_set() and latest.exists():
            step = posttrain._state(latest)['step']
            snapshot = args.run / f'step-{step}.pt'
            if not snapshot.exists():
                snapshot.hardlink_to(latest)


if __name__ == '__main__':
    main()
