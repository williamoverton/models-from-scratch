"""Freeze all draws before training so both forks get identical shared updates.

uv run --locked python scripts/waltzer_assistant/lesson_plan.py "$lab" warm
uv run --locked python scripts/waltzer_assistant/lesson_plan.py "$lab" compare
"""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from itertools import batched
from pathlib import Path
from random import Random
from threading import Event

import reason_lessons
import tool_lessons
from foundation_data import turns
from model_tokenizer import Tokenizer
from simple_cases import cases
from tool_calling.batching import _open_split, read_bundle_manifest
from tool_calling.framing import format_record
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import ToolBase

BATCH = 6
GENERAL = {'chat': 38, 'dialogue': 12, 'bool': 10, 'format': 5, 'short': 10, 'ground': 25}
EXERCISES = {'tracking': 10, 'arithmetic': 10, 'logic': 5}
BUNDLE = Path('datasets/tool-calling-bundle-v3-32k')


def encode(tokenizer, case):
    """Supervise calls and answers, but treat preceding dialogue as user-supplied history."""
    framed = format_record(tokenizer, case)
    if len(case['messages']) > 2 and not any('tool_call' in m for m in case['messages']):
        end = next(i for i in reversed(range(len(framed['tokens'])))
                   if framed['tokens'][i] == tokenizer.control_token_ids['<ASSISTANT>'])
        framed['loss_mask'][:end] = [False] * end
    return framed


def _conversations():
    """Teach ordinary replies as well as short contracts, including first-turn stops."""
    rng = Random(42)
    while True:
        group = list(cases('train', shuffle=rng))
        rng.shuffle(group)
        for example in group:
            pairs = example['turns']
            question, answer = pairs[-1]
            if answer in ('Yes.', 'No.') and rng.randrange(4):
                yes, no = rng.choice((('YES', 'NO'), ('yes', 'no')))
                options = [yes, no]
                rng.shuffle(options)
                prompt = f'{question} Reply with {options[0]} or {options[1]} only.'
                pairs = [(prompt, yes if answer == 'Yes.' else no)]
            if len(pairs) > 1 and rng.randrange(2):
                pairs = pairs[:1]
            yield turns(example['kind'], pairs)


def _pool(lab, name):
    """Cycle the fixed pool without replacement within a pass."""
    path = lab / 'pool' / f'train-{name}.jsonl'
    manifest = json.loads((lab / 'pool/manifest.json').read_bytes())
    if _sha256(path) != manifest['pools'][path.name]['sha256'] or not path.stat().st_size:
        raise ValueError(f'Empty or changed pool: {path}')
    while True:
        with path.open() as stream:
            yield from map(json.loads, stream)


def _general(lab, tokenizer, *, skip):
    """Draw balanced binary and span batches. Forks advance past the warmup data."""
    rng = Random(42)
    streams = {k: _pool(lab, k) for k in ('chat', 'dialogue', 'yes', 'no', 'format', 'span', 'missing')}
    streams['short'] = _conversations()
    for cycle in range(skip + 40):
        names = list(Counter(GENERAL).elements())
        rng.shuffle(names)
        batches = defaultdict(list)
        for name in names:
            mix = {'ground': ['span', 'missing'], 'bool': ['yes', 'no']}.get(name, [name])
            rows = []
            for i in range(BATCH):
                case = next(streams[mix[i % len(mix)]])
                if rng.randrange(4) == 0:
                    # Unrelated but fully specified menus break the shortcut 'tool present = call'.
                    case['tools'] = tool_lessons.lesson('train', 'lookup', rng.randrange(10**8))['tools']
                if cycle >= skip:
                    rows.append(encode(tokenizer, case))
            if rows:
                batches[name].extend(rows)
        if cycle < skip:
            continue
        # Avoid paying the longest reply's padding cost on every chat update.
        for name in ('chat', 'dialogue', 'format'):
            batches[name].sort(key=lambda row: len(row['tokens']))
        choices = {name: list(batched(rows, BATCH, strict=True)) for name, rows in batches.items()}
        for group in choices.values():
            rng.shuffle(group)
        for name in names:
            yield name, choices[name].pop()


def original_calls(lab, count, seed):
    """Draw once across the entire v3 corpus. Read the selected row groups in disk order."""
    bundle = read_bundle_manifest(BUNDLE, ToolBase.load(lab / 'base'))
    info = bundle.splits['train']
    path = BUNDLE / 'train.parquet'
    if _sha256(path) != info['sha256']:
        raise ValueError('v3 training split changed')
    order = Random(seed).sample(range(info['records']), count)
    with ExitStack() as stack:
        source = _open_split(stack, path, info, bundle.tokenizer, Event())
        chosen = {i: source[i] for i in sorted(order)}
    for i in order:
        record = chosen.pop(i)
        yield {'tokens': record.tokens.tolist(), 'loss_mask': record.mask.tolist()}


class Plan:
    """Ordered, variable-length batches with identities for recovery and paired comparisons."""

    def __init__(self, lab, name, stack):
        self.path = lab / f'{name}.jsonl'
        self.output = stack.enter_context(self.path.open('x'))
        self.counts = defaultdict(Counter)
        self.shared = sha256()
        self.targets = sha256()

    def add(self, name, rows, *, shared=True):
        """Log effective lengths, not right padding, and hash every assistant token."""
        line = json.dumps([name, rows], separators=(',', ':'))
        print(line, file=self.output)
        if shared:
            self.shared.update(line.encode())
        self.counts[name]['updates'] += 1
        for row in rows:
            tokens = row['tokens']
            target = [v for v, active in zip(tokens, row['loss_mask'], strict=True) if active]
            self.targets.update(json.dumps(target).encode())
            self.counts[name].update(rows=1, inputs=len(tokens) - 1, targets=len(target))

    def finish(self):
        """Publish the sidecar last; partial plans cannot start a new run."""
        self.output.close()
        info = {'tokenizer': _sha256(self.path.parent / 'base/tokenizer.json'), 'sha256': _sha256(self.path),
                'counts': self.counts, 'shared': self.shared.hexdigest(), 'targets': self.targets.hexdigest()}
        self.path.with_suffix('.json').write_text(json.dumps(info, indent=2) + '\n')
        print(self.path.name, info, flush=True)


def prepare(lab, stage):
    """Create either the common 4K start or both 16K forks."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    with ExitStack() as stack:
        if stage == 'warm':
            warm = Plan(lab, 'warm', stack)
            for name, rows in _general(lab, tokenizer, skip=0):
                warm.add(name, rows)
            warm.finish()
            return
        direct, reason = (Plan(lab, arm, stack) for arm in ('direct', 'reason'))
        general = _general(lab, tokenizer, skip=40)
        v3 = original_calls(lab, 4000 * BATCH, 42)
        rng = Random(42)
        counts = Counter()
        for _ in range(160):
            mix = {'general': 25, 'v3': 25, 'lookup': 10, 'ordered': 10, 'decline': 5, **EXERCISES}
            names = list(Counter(mix).elements())
            rng.shuffle(names)
            for name in names:
                start = counts[name] * BATCH
                counts[name] += 1
                indices = range(start, start + BATCH)
                if name in EXERCISES:
                    for branch in (direct, reason):
                        rows = [encode(tokenizer, reason_lessons.lesson('train', name, i, direct=branch is direct))
                                for i in indices]
                        branch.add(name, rows, shared=False)
                    continue
                if name == 'general':
                    name, rows = next(general)
                elif name == 'v3':
                    rows = [next(v3) for _ in indices]
                else:
                    rows = [encode(tokenizer, tool_lessons.lesson('train', name, i)) for i in indices]
                direct.add(name, rows)
                reason.add(name, rows)
        if direct.shared.digest() != reason.shared.digest() or direct.targets.digest() != reason.targets.digest():
            raise ValueError('Unmatched shared updates or target tokens')
        direct.finish()
        reason.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('stage', choices=('warm', 'compare'))
    args = parser.parse_args()
    prepare(args.lab, args.stage)
