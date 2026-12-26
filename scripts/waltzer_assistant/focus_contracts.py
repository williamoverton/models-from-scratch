"""Does the assistant follow an unfamiliar label or just repeat the trained key?

uv run --locked python scripts/waltzer_assistant/focus_contracts.py "$fork" prepare
uv run --locked python scripts/waltzer_assistant/focus_contracts.py "$fork" score "$checkpoint"
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random

from cf_plan import _checked, _key, completion, lesson, operation, prefix
from cf_route_score import _score
from focus_formats import _motion, diagnostic
from focus_panel import held_out
from focus_plan import replay
from lesson_plan import Plan
from model_tokenizer import Tokenizer

TRAIN = ('count', 'amount', 'answer', 'stock', 'sum', 'remaining', 'total', 'balance', 'value', 'qty',
         'number', 'items', 'tally', 'units', 'left', 'size')
PROBE = ('result', 'quantity', 'final_count', 'box_size', 'zora', 'keld')


def _rename(case, key):
    """Replace only the last format cue and the matching response label, never the quantity."""
    first, *rest = case['messages']
    answer = case['target']['content']
    old, new = ('"count":', f'"{key}":') if answer.startswith('{') else ('Count:', f'{key.capitalize()}:')
    body, marker, suffix = first['content'].rpartition(old)
    if not marker or answer.count(old) != 1:
        raise ValueError('Expected a matching label in the user request and response')
    return {**case, 'messages': [{**first, 'content': body + new + suffix}, *rest],
            'target': {'role': 'assistant', 'content': answer.replace(old, new)}}


def probes():
    """Use the same unseen key across labels, JSON, user and tool for each fact pattern."""
    for case in diagnostic():
        task, style = case['task'].split('_')
        if style not in ('json', 'label'):
            continue
        _, _, idx, variant = case['pair'].split('-')
        key = PROBE[(int(idx) + int(variant)) % len(PROBE)]
        yield {**_rename(case, key), 'task': f'{task}_{style}_{key}'}


def _lesson(tokenizer, case):
    """Derive the exact marked target from the original question generator."""
    answer = completion(tokenizer, case['target'])
    if 'plan' in case:
        answer = operation(tokenizer, case) + answer
    _checked(tokenizer, case, answer)
    return lesson(prefix(tokenizer, case), answer)


def prepare(lab):
    """Use the format plan verbatim except for the keys in its 4,376 structured requests."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    held = held_out(lab) | {_key(prefix(tokenizer, case)) for case in probes()}
    replacements, counts, seen = {}, Counter(), set()
    rng = Random(6612)
    for i in range(1800):
        group = _motion(i, varied=True, mix=True)
        for k in range(0, len(group), 2):
            if group[k]['target']['content'].isdigit():
                continue
            key = rng.choice(TRAIN)
            for case in group[k:k + 2]:
                changed = _rename(case, key)
                prompt = _key(prefix(tokenizer, changed))
                if prompt in held or prompt in seen:
                    raise ValueError('Duplicate or reserved renamed request')
                seen.add(prompt)
                replacements[_key(prefix(tokenizer, case))] = (_lesson(tokenizer, case), _lesson(tokenizer, changed))
                counts[key] += 1
    with ExitStack() as stack:
        plan = Plan(lab, 'focus-contracts', stack)
        for name, batch in replay(lab, tokenizer, held, 'focus-format', 0, 6000):
            if name == 'motion':
                for i, row in enumerate(batch):
                    key = _key(row['tokens'][:row['loss_mask'].index(True)])
                    if key in replacements:
                        original, batch[i] = replacements.pop(key)
                        if original != row:
                            raise ValueError('Changed teacher answer')
            plan.add(name, batch, shared=name.startswith('review_'))
        if replacements:
            raise ValueError('Some format targets were not present in the source plan')
        plan.finish()
    print('KEYS', counts.total(), dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('prepare')
    actions.add_parser('score').add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.lab)
    else:
        cases = list(probes())
        for path in args.checkpoints:
            _score(args.lab, path, 'focus-keys', cases)
