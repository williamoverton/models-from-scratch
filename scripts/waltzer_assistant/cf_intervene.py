"""Development diagnostic: keep, blank or swap a model's own generated operation.

uv run --locked python scripts/waltzer_assistant/cf_intervene.py "$checkpoint"
uv run --locked python scripts/waltzer_assistant/cf_intervene.py "$balance_checkpoint" --subtotal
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
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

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


def _operations(model, tokenizer, cases):
    """Compare public continuations under the original, equally long filler and opposite prefix."""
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
    return by_task


def _subtotals(model, tokenizer, cases):
    """Alter the model's own correct subtotal by one without changing the operation length."""
    ordinary = predict(model, tokenizer, cases, limit=96)
    by_task = defaultdict(Counter)
    prompts, indices = [], []
    for i, (case, turn) in enumerate(zip(cases, ordinary, strict=True)):
        counts = by_task[case['task']]
        counts['n'] += 1
        op = turn.tokens[:turn.visible_start]
        if not op:
            continue
        generated = tokenizer.decode(op[1:-1])
        if generated != case['subtotal']:
            continue
        counts['exact_operation'] += 1
        # Only the value changes. Separate the first result from its use as the next operand.
        expression, right = generated.split('=')
        value, last = right.split(';')
        rest = last[len(value):]
        direction = 1 if (i // 4) % 2 else -1
        for delta in (direction, -direction):
            changed = str(int(value) + delta)
            variants = {'keep': op}
            for name, a, b in (('first', changed, value), ('carry', value, changed), ('both', changed, changed)):
                variants[name] = [op[0], *tokenizer.encode(f'{expression}={a};{b}{rest}'), op[-1]]
            if all(len(v) == len(op) for v in variants.values()):
                break
        else:
            continue
        counts['eligible'] += 1
        history = prefix(tokenizer, case)
        for name, replacement in variants.items():
            prompts.append(history + replacement)
            indices.append((i, name, delta))
    if not prompts:
        raise ValueError('No exact generated subtotals with a length-matched alternative')
    outputs = generate(model, tokenizer, prompts, [cases[i]['tools'] for i, _, _ in indices], limit=64)
    for (i, name, delta), result in zip(indices, outputs, strict=True):
        case = cases[i]
        counts = by_task[case['task']]
        if result.visible_start:
            result.fail('second operation')
        counts[name + '_changed'] += int(result.response != ordinary[i].response)
        counts[name + '_correct'] += int(outcome(case, result))
        shifted = str(int(case['target']['content']) + delta)
        counts[name + '_follows'] += int(result.response.get('content') == shifted)
    return by_task


def run(checkpoint, *, subtotal):
    """Persist aggregate effects only, keeping ordinary predictions and diagnostics separate."""
    lab = checkpoint.parents[1]
    name = 'intervene-subtotal' if subtotal else 'intervene'
    dest = lab / 'reports' / f'{name}-{checkpoint.parent.name}-{checkpoint.stem}.json'
    if dest.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use an unmeasured, frozen planning checkpoint')
    model, tokenizer = load_assistant(lab, checkpoint)
    if subtotal:
        cases = [case for case in panel(lab, 'subtotal') if 'subtotal' in case]
        by_task = _subtotals(model, tokenizer, cases)
    else:
        cases = [case for pair in _pairs(lab) for case in pair]
        by_task = _operations(model, tokenizer, cases)
    report = {'sha256': _sha256(checkpoint), 'panel': sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest(),
              'tasks': by_task, 'total': sum(by_task.values(), Counter())}
    with dest.open('x') as stream:
        json.dump(report, stream, indent=2)
    print('INTERVENTION', dest, report['total'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--subtotal', action='store_true', help='Perturb the calculated and carried counts')
    args = parser.parse_args()
    run(args.checkpoint, subtotal=args.subtotal)
