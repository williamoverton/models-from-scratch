"""Compare direct calls, short mode labels and an ordered field map on identical lessons.

uv run --locked python scripts/waltzer_assistant/focus_binding.py "$fork" prepare
uv run --locked python scripts/waltzer_assistant/focus_binding.py "$fork" order CHECKPOINT ...
All results are scripted observations. Reversing a signature must also reverse its arguments.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import batched, product
from pathlib import Path
from random import Random

import focus_services
from cf_plan import _checked, _key, completion, lesson, operation, prefix
from cf_route_score import _score
from focus_panel import check_group, held_out
from focus_plan import replay
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer


def _reverse(turn):
    """A changed positional schema applies to previous calls as well as the next target."""
    if 'tool_call' not in turn:
        return turn
    call = turn['tool_call']
    return {**turn, 'tool_call': {**call, 'arguments': call['arguments'][::-1]}}


def reorder(case, menu, fields):
    """Preserve the spoken request and meaning while perturbing two independent orders."""
    tools = case['tools'][::-1] if menu else case['tools']
    if not fields:
        return {**case, 'tools': tools}
    return {**case, 'tools': [{**t, 'parameters': t['parameters'][::-1]} for t in tools],
            'messages': [_reverse(m) for m in case['messages']], 'target': _reverse(case['target'])}


def order_panel():
    """Hold out 2- and 3-slot requests. Require all four exact calls, not just valid proposals."""
    for i in range(300):
        call = focus_services.group('dev', i)[0]
        size = len(call['target']['tool_call']['arguments'])
        if size == 1:
            continue
        for menu, fields in product((False, True), repeat=2):
            case = reorder(call, menu, fields)
            yield {**case, 'task': f'order_{size}_{int(menu)}{int(fields)}', 'pair': f'order-{i}'}


def _labels(case, original):
    """Describe the choice or bind each declared key to evidence; never fill a missing value."""
    task = case['task']
    if task == 'unavailable':
        return 'decline', 'decline'
    if task in ('known', 'result'):
        return 'read', 'read'
    mode = 'ask' if task == 'ask' else 'lookup'
    proposal = (original if task == 'ask' else case)['target']['tool_call']
    tool = next(t for t in case['tools'] if t['name'] == proposal['name'])
    slots = zip(tool['parameters'], proposal['arguments'], strict=True)
    binding = ';'.join(k + '=' + ('?' if k == case.get('missing') else v) for k, v in slots)
    return mode, binding


def _encode(tokenizer, cases, held, labels, stats):
    """Only the optional bounded operation differs across the three targets."""
    check_group(tokenizer, cases, ())
    original = next(case for case in cases if case['task'] == 'call')
    for case in cases:
        question = prefix(tokenizer, case)
        key = _key(question)
        if key in held:
            raise ValueError('Evaluation prefix in tool training')
        final = completion(tokenizer, case['target'])
        mode, fields = _labels(case, original)
        if labels.setdefault(key, (final, mode, fields)) != (final, mode, fields):
            raise ValueError(f'Conflicting labels for {case["pair"]}')
        stats[case['task']] += 1
        answers = [lesson(question, final)]
        for label in (mode, fields):
            output = operation(tokenizer, {'plan': label}) + final
            _checked(tokenizer, case, output)
            answers.append(lesson(question, output))
        yield answers


def prepare(lab):
    """Half new service contrasts, a quarter recent question review and a quarter older rehearsal."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    held = held_out(lab)
    held.update(_key(prefix(tokenizer, row)) for row in order_panel())
    sources = [replay(lab, tokenizer, held, name, offset, count) for name, offset, count in (
        ('focus-many', 0, 1500), ('broad-direct', 17720, 750), ('route-shuffle', 3500, 750))]
    labels, stats = {}, Counter()
    rng = Random(614)
    with ExitStack() as stack:
        arms = [Plan(lab, 'focus-tool-' + name, stack) for name in ('direct', 'mode', 'map')]
        for block in range(250):
            items = []
            for i in range(block * 6, block * 6 + 6):
                group = focus_services.group('train', i)
                # Supply the same information in a second menu. Reverse the declared order
                # independently of the user's wording and keep the speaker turns intact.
                for menu, fields in ((False, False), (True, True)):
                    rows = [reorder(row, menu, fields) for row in group]
                    items.extend(_encode(tokenizer, rows, held, labels, stats))
            rng.shuffle(items)
            schedule = [('service', list(zip(*b, strict=True))) for b in batched(items, BATCH, strict=True)]
            for src, count in zip(sources, (6, 3, 3), strict=True):
                for _ in range(count):
                    name, batch = next(src)
                    schedule.append(('review_' + name, [batch] * len(arms)))
            rng.shuffle(schedule)
            for name, batches in schedule:
                for arm, rows in zip(arms, batches, strict=True):
                    arm.add(name, rows, shared=name != 'service')
        for arm in arms:
            arm.finish()
    print('BINDING', len(labels), 'distinct prompts', stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('prepare')
    actions.add_parser('order').add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.lab)
    else:
        panel = list(order_panel())
        for path in args.checkpoints:
            _score(args.lab, path, 'focus-order', panel)
