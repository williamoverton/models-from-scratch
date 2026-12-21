"""Local paired diagnostics using public BabyLM 2026 data, not leaderboard scores."""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import batched
import json
from pathlib import Path
import random
from statistics import fmean

from model_tokenizer import Tokenizer
import torch
from torch.nn import functional as F

from shared.precision import autocast

from .draft import build_model
from .train_tokenizer import TOKENIZER, TOKENIZER_64K
from .trial import ROOT, checkpoint_config


_DATA = ROOT / 'babylm/evaluation_data/full_eval'


def _rows(name):
    """Stream local benchmark records without importing any dataset code."""
    with (_DATA / f'{name}.jsonl').open() as stream:
        for line in stream:
            yield json.loads(line)


def _concepts(final):
    """Keep four distractor types together and hold out entire properties."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in _rows('comps/comps_wugs'):
        groups[row['property']][row['acceptable_concept']].append(row['base_id'])
    rng = random.Random(6105)
    properties = rng.sample(sorted(groups), 512)
    selected = set()
    for prop in properties[256:] if final else properties[:256]:
        concepts = groups[prop]
        selected.update(concepts[rng.choice(sorted(concepts))])
    for form in ('base', 'wugs', 'wugs_dist-before', 'wugs_dist-in-between'):
        for row in _rows(f'comps/comps_{form}'):
            key = row.get('base_id', row['id'])
            if key in selected:
                suffix = ' ' + row['property_phrase']
                yield form, key, row['property'], [(row[f'prefix_{kind}'], suffix)
                                                   for kind in ('acceptable', 'unacceptable')]


def _tracking(final):
    """Separate scenes, not individual questions about the same boxes."""
    rows = [row for row in _rows('entity_tracking/regular')
            if not any('nothing' in option for option in row['options'])]
    scenes = sorted({row['sample_id'] for row in rows})
    random.Random(6106).shuffle(scenes)
    selected = set(scenes[len(scenes) // 2:] if final else scenes[:len(scenes) // 2])
    for row in rows:
        if row['sample_id'] in selected:
            # Move the trailing space into the completion so it can merge with the word.
            prefix = row['input_prefix'].removesuffix(' ')
            suffixes = [(row['input_prefix'] + option)[len(prefix):] for option in row['options']]
            yield f"boxes-{row['numops']}", row['example_id'], row['sample_id'], [(prefix, s) for s in suffixes]


def _scores(model, tokenizer, choices):
    """Sum causal log probabilities of completions only, ignoring right padding."""
    ids, rows, positions, lengths = [], [], [], []
    for index, (prefix, suffix) in enumerate(choices):
        left = tokenizer.encode(prefix)
        tokens = tokenizer.encode(prefix + suffix)
        if tokens[:len(left)] != left or not left or len(tokens) == len(left):
            raise ValueError(f'Unstable boundary between {prefix!r} and {suffix!r}')
        ids.append(tokens)
        lengths.append(len(tokens) - len(left))
        rows.extend([index] * lengths[-1])
        positions.extend(range(len(left) - 1, len(tokens) - 1))
    width = max(map(len, ids))
    batch = torch.tensor([x + [0] * (width - len(x)) for x in ids], device='cuda')
    indices = torch.tensor(rows, device='cuda')
    steps = torch.tensor(positions, device='cuda')
    hidden = model.hidden(batch[:, :-1])
    logits = model.scores(batch[:, :-1], hidden, (indices, steps))
    losses = F.cross_entropy(logits, batch[indices, steps + 1], reduction='none')
    return [-sum(values) for values in _split(losses.tolist(), lengths)]


def _split(values, lengths):
    """Recover variable-length answer groups in input order."""
    start = 0
    for length in lengths:
        yield values[start:start + length]
        start += length


@torch.inference_mode()
def evaluate(model, tokenizer, cases):
    """The first choice is correct upstream; require it to beat every foil strictly."""
    records = defaultdict(list)
    with autocast():
        for batch in batched(cases, 8):
            choices = [choice for *_, options in batch for choice in options]
            scores = _scores(model, tokenizer, choices)
            groups = _split(scores, [len(options) for *_, options in batch])
            for (task, key, group, _), values in zip(batch, groups, strict=True):
                records[task].append({'id': key, 'group': group, 'margin': values[0] - max(values[1:])})
    return records


def main() -> None:
    """Save paired margins for a frozen checkpoint, keeping the two splits separate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    meta = saved['metadata']
    step = saved['step'] if saved['kind'] == 'best' else saved['progress']['step']
    split = 'final' if args.final else 'periodic'
    output = args.checkpoint.parent / f'knowledge-{split}-{step}.json'
    if output.exists():
        raise FileExistsError(output)
    path = {32768: TOKENIZER, 65536: TOKENIZER_64K}[meta['vocab_size']]
    if sha256(path.read_bytes()).hexdigest() != meta['tokenizer_sha256']:
        raise ValueError('Wrong tokenizer for this checkpoint.')
    tokenizer = Tokenizer.load(path)
    model = build_model(meta['vocab_size'], checkpoint_config(meta['settings']),
                        pass_conditioning=meta.get('pass_conditioning', False)).cuda().eval()
    model.load_state_dict(saved['model'])
    results = evaluate(model, tokenizer, _concepts(args.final))
    results.update(evaluate(model, tokenizer, _tracking(args.final)))
    with output.open('x') as stream:
        json.dump({'checkpoint': str(args.checkpoint), 'split': split, 'tasks': results}, stream, allow_nan=False)
    for task, rows in results.items():
        print(task, len(rows), f"{fmean(row['margin'] > 0 for row in rows):.2%}")


if __name__ == '__main__':
    main()
