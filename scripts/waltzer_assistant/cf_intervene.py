"""Development diagnostic: keep, blank or swap a model's own generated operation.

uv run --locked python scripts/waltzer_assistant/cf_intervene.py "$checkpoint"
No reference operation or answer is inserted. Intervened scores aren't assistant benchmarks.
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from cf_plan import prefix
from cf_score import panel
from rollouts import generate, outcome, predict
from score_assistant import load
from tool_calling.prepare_data import _sha256

# Paired requests have different correct final outputs. The model may generate
# identical operations anyway; this is informative, not grounds for exclusion.
PAIRS = (('read', 'other'), ('judge', 'opposite'), ('math', 'math_flip'),
         ('rule', 'rule_flip'), ('track', 'track_flip'), ('call', 'given'))


def _pairs(lab):
    """Use both directions of each changed question, fact, instruction or operation."""
    groups = defaultdict(dict)
    for case in panel(lab, 'dev'):
        groups[case['pair']][case['task']] = case
    for group in groups.values():
        for left, right in PAIRS:
            if left in group:
                yield group[left], group[right]


def run(checkpoint):
    """Compare public continuations under the original, equally long filler and opposite prefix."""
    lab = checkpoint.parents[1]
    dest = lab / 'reports' / f'intervene-{checkpoint.parent.name}-{checkpoint.stem}.json'
    if dest.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use an unmeasured, frozen planning checkpoint')
    model, tokenizer = load(lab, checkpoint)
    cases = [case for pair in _pairs(lab) for case in pair]
    ordinary = predict(model, tokenizer, cases, limit=96)
    filler, = tokenizer.encode('.')
    by_task = defaultdict(Counter)
    prompts, menus, indices = [], [], []
    for i, turn in enumerate(ordinary):
        other = ordinary[i ^ 1]
        group = by_task[cases[i - i % 2]['task']]
        group['n'] += 1
        if not (turn.visible_start and other.visible_start):
            continue
        op = turn.tokens[:turn.visible_start]
        opposite = other.tokens[:other.visible_start]
        group['eligible'] += 1
        group['different'] += int(op != opposite)
        group['same_length'] += int(len(op) == len(opposite))
        history = prefix(tokenizer, cases[i])
        blank = [op[0], *([filler] * (len(op) - 2)), op[-1]]
        for variant, replacement in (('keep', op), ('blank', blank), ('swap', opposite)):
            prompts.append(history + replacement)
            menus.append(cases[i]['tools'])
            indices.append((i, variant))
    if not prompts:
        raise ValueError('No pair generated two complete operations')
    outputs = generate(model, tokenizer, prompts, menus, limit=64)
    for (i, variant), result in zip(indices, outputs, strict=True):
        group = by_task[cases[i - i % 2]['task']]
        # Starting another operation after the inserted one violates the wire protocol.
        if result.visible_start:
            result.fail('second operation')
        original = ordinary[i]
        correct = outcome(cases[i], result)
        group[variant + '_correct'] += int(correct)
        group[variant + '_changed'] += int(result.response != original.response)
        group[variant + '_foil'] += int(outcome(cases[i ^ 1], result))
        group[variant + '_lost'] += int(outcome(cases[i], original) and not correct)
        group[variant + '_gained'] += int(correct and not outcome(cases[i], original))
    report = {'sha256': _sha256(checkpoint), 'panel': sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
              'tasks': by_task, 'total': sum(by_task.values(), Counter())}
    with dest.open('x') as stream:
        json.dump(report, stream, indent=2)
    print('INTERVENTION', dest, report['total'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    run(parser.parse_args().checkpoint)
