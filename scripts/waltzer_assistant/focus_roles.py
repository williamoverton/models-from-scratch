"""Change who handed what to whom, then compare sparse and per-person working.

uv run --locked python scripts/waltzer_assistant/focus_roles.py "$fork" prepare
uv run --locked python scripts/waltzer_assistant/focus_roles.py "$fork" score "$checkpoint"
"""

import argparse
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from random import Random

import focus_direction
from cf_plan import _checked, _key, completion, lesson, operation, prefix
from cf_route_score import _score
from focus_panel import held_out
from focus_people import _TRAIN, _subtotal
from focus_plan import NUMBERS, replay
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer


def pair(index):
    """Keep all facts and questions fixed except for the direction of one transfer."""
    rng = Random(f'accounts:{index}')
    names, items = _TRAIN
    main, peer = rng.sample(names.split(), 2)
    item = rng.choice(items.split())
    start, a, b = rng.choice(NUMBERS)
    transfer_first = rng.choice((True, False))
    moved, delta = (a, b) if transfer_first else (b, a)
    delta *= rng.choice((-1, 1))
    # Keep both inventories positive and both comparisons unambiguous under reversal.
    other = rng.choice([n for n in range(moved + 1, 38) if n != start
                        and abs(n - start - delta) != 2 * moved])
    first, last = rng.sample([(main, start), (peer, other)], 2)
    left, i = first
    right, j = last
    intro = rng.choice((f'{left} has {i} {item} and {right} has {j}.',
                        f'{item.title()} on hand: {left} = {i} / {right} = {j}.',
                        f'{left} counted {i} {item}. {right} counted {j} {item}.',
                        f'The list of {item} reads {i} for {left}, {j} for {right}.',
                        f'Before lunch, {left} owned {i} {item}, while {right} owned {j}.'))
    verb = rng.choice(('won', 'collected', 'found')) if delta > 0 else rng.choice(('lost', 'discarded', 'used'))
    separate = f'{main} {verb} {abs(delta)}'
    transfer = rng.choice(('{giver} handed {n} to {receiver}', '{receiver} got {n} from {giver}',
                           '{giver} gave {receiver} {n}', '{receiver} collected {n} from {giver}',
                           '{n} went from {giver} to {receiver}'))
    questions = [
        rng.choice((f'What was the starting quantity for {main}?', f'How many did {main} own originally?',
                    f'Before anything happened, how many {item} belonged to {main}?')),
        rng.choice((f'Right after the first event, what did {main} have?',
                    f'How many for {main} if we count only the earlier change?',
                    f'What was the count for {main} at the halfway point?')),
        rng.choice((f'What is the new total for {main}?', f'After all this, how many does {main} own?',
                    f'What is {main} left with at the end?')),
        rng.choice((f'What is the new total for {peer}?', f'After all this, how many does {peer} own?',
                    f'How many {item} has {peer} got now?')),
        f'Does {main} now have more than {peer}? Reply YES or NO.',
        rng.choice(('Who has the larger amount now?', 'Who finished with more?')) + ' Give just the name.',
    ]
    for k in range(4):
        questions[k] += rng.choice(('', ' Just the number.', ' No words, please.', ' Use digits.'))
    lead = rng.randrange(4) == 0
    for sign in (-1, 1):
        giver, receiver = (main, peer) if sign < 0 else (peer, main)
        exchange = transfer.format(giver=giver, receiver=receiver, n=moved)
        e, f = (exchange, separate) if transfer_first else (separate, exchange)
        scene = f'{intro} First, {e}. After that, {f}.'
        x, y = (sign * moved, delta) if transfer_first else (delta, sign * moved)
        end, balance = start + x + y, other - sign * moved
        answers = (start, start + x, end, balance, 'YES' if end > balance else 'NO', main if end > balance else peer)
        primary = f'{main}:{_subtotal(start, x, y)}'
        secondary = f'{peer}:{other}{-sign * moved:+}'
        # Two full workings can exceed the operation limit. Compare the two named balances.
        comparison = f'{main}:{end};{peer}:{balance}'
        notes = (f'{main}:{start}', f'{main}:{start}{x:+}', primary, secondary, comparison, comparison)
        for k, (q, answer, note) in enumerate(zip(questions, answers, notes, strict=True)):
            text = f'{q}\n{scene}' if lead else f'{scene}\n{q}'
            case = {'tools': [], 'messages': [{'role': 'user', 'content': text}], 'task': 'accounts',
                    'target': {'role': 'assistant', 'content': str(answer)}}
            yield case, _subtotal(start, x, y) if k == 2 else None, note


def prepare(lab):
    """Each arm sees 18,000 identical requests, balanced by direction, and 50% common replay."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    held = held_out(lab) | {_key(prefix(tokenizer, c)) for c in focus_direction.cases()}
    reviews = [replay(lab, tokenizer, held, name, offset, 750) for name, offset in (
        ('focus-many', 2700), ('focus-teacher', 750), ('route-shuffle', 1000), ('broad-direct', 14500))]
    rng = Random(192)
    seen = set()
    with ExitStack() as stack:
        arms = [Plan(lab, 'focus-role-' + arm, stack) for arm in ('sparse', 'trace')]
        for block in range(250):
            examples = []
            for i in range(block * 6, block * 6 + 6):
                for case, sparse, trace in pair(i):
                    prompt = prefix(tokenizer, case)
                    key = _key(prompt)
                    if key in held or key in seen:
                        raise ValueError('Repeated or reserved account prompt')
                    seen.add(key)
                    final = completion(tokenizer, case['target'])
                    versions = []
                    for note in (sparse, trace):
                        output = operation(tokenizer, {'plan': note}) + final if note else final
                        _checked(tokenizer, case, output)
                        versions.append(lesson(prompt, output))
                    examples.append(versions)
            rng.shuffle(examples)
            schedule = [('accounts', list(zip(*b, strict=True))) for b in batched(examples, BATCH, strict=True)]
            for review in reviews:
                for _ in range(3):
                    kind, rows = next(review)
                    schedule.append(('review_' + kind, [rows, rows]))
            rng.shuffle(schedule)
            for kind, batches in schedule:
                for arm, rows in zip(arms, batches, strict=True):
                    arm.add(kind, rows, shared=kind != 'accounts')
        for arm in arms:
            arm.finish()
    print('ACCOUNTS', len(seen), 'distinct prompts')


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
        cases = list(focus_direction.cases())
        for checkpoint in args.checkpoints:
            _score(args.lab, checkpoint, 'focus-direction', cases)
