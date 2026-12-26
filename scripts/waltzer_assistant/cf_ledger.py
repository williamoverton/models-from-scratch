"""Compare calling and computing with computing from an already supplied record.

uv run --locked python scripts/waltzer_assistant/cf_ledger.py "$fork" CHECKPOINT ...
Only the correct proposal unlocks the four offline observations. Nothing is dispatched.
"""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

from rollouts import observation, outcome, predict
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

_TRAIN = (
    ('player', 'points', 'won', 'lost'), ('student', 'credits', 'earned', 'spent'),
    ('club', 'members', 'joined', 'left'), ('group', 'badges', 'gained', 'lost'),
    ('collection', 'prints', 'added', 'removed'), ('team', 'stars', 'awarded', 'deducted'),
    ('wallet', 'tokens', 'deposited', 'withdrawn'), ('farm', 'chickens', 'bought', 'sold'),
)
_DEV = (
    ('museum', 'exhibits', 'added', 'removed'), ('account', 'miles', 'earned', 'used'),
    ('class', 'pupils', 'enrolled', 'departed'), ('garden', 'trees', 'planted', 'removed'),
)


def scene(rng, numbers, *, dev=False):
    """One exact lookup, four unseen alternative outcomes and one self-contained question."""
    start, a, b = numbers
    field, unit, up, down = rng.choice(_DEV if dev else _TRAIN)
    key = ('Q' if dev else rng.choice('ALTX')) + str(rng.randrange(1000, 9999))
    stem = f'{field} {key}'
    request = rng.choice((f'What is the final {unit} count for {stem}?',
                          f'How many {unit} does {stem} have now?',
                          f'Give the new total of {unit} for {stem}.'))
    if dev:
        request = f'After both changes, what is the count of {unit} for {stem}?'
    request += rng.choice((' Only the number.', ' Reply in digits.', ' Just the number.'))
    user = {'role': 'user', 'content': request}
    descriptions = [f'Return the starting {unit} count and changes by {field}.',
                    f'Find the contact name for a {field}.', f'Get the {field} registration date.',
                    f'Check the maximum allowed {unit} per {field}.']
    if dev:
        descriptions[0] = f'Look up the {unit} history including the opening amount and subsequent entries.'
    names = rng.sample(range(10, 99), rng.randint(2, 4))
    tools = [{'name': f'fn_{n}', 'description': descriptions[i], 'parameters': [field]}
             for i, n in enumerate(names)]
    call = {'role': 'assistant', 'tool_call': {'name': tools[0]['name'], 'arguments': [key]}}
    rng.shuffle(tools)
    initial = {'tools': tools, 'task': 'lookup', 'messages': [user], 'target': call}
    opening = rng.choice((f'Initial {unit}: {start}', f'{stem} started with {start} {unit}',
                          f'Opening count = {start}', f'{start} {unit} at the start'))
    layout = rng.choice(('{verb}: {n}', '{n} {verb}', '{verb} {n} {unit}'))
    gap = rng.choice((' | ', '. ', '; ', '\n'))
    if dev:
        opening, layout = f'Starting amount for {stem}: {start} {unit}', '{verb} {n}'

    def event(amount):
        """Keep wording and presentation fixed while each direction changes independently."""
        return layout.format(verb=up if amount > 0 else down, n=abs(amount), unit=unit)

    variants = []
    for x in (a, -a):
        for y in (b, -b):
            subtotal = start + x
            result = {'role': 'tool', 'content': gap.join((opening, event(x), event(y)))}
            variants.append({'tools': tools, 'task': 'two', 'messages': [user, call, result],
                             'target': {'role': 'assistant', 'content': str(subtotal + y)},
                             'subtotal': f'{start}{x:+}={subtotal};{subtotal}{y:+}'})
    known = rng.choice(variants)
    facts = known['messages'][-1]['content']
    supplied = rng.choice((f'{facts}. {request}', f'{request} Here is the record: {facts}.'))
    return [initial, *variants, {**known, 'messages': [{'role': 'user', 'content': supplied}]}]


def groups():
    """Hold domain, handle, number combination and wording apart from the new training set."""
    from cf_subtotal import _operands

    rng = Random(7009)
    return [scene(rng, numbers, dev=True) for numbers in rng.sample(list(_operands({3})), 96)]


def evaluate(lab, checkpoint):
    """Treat a wrong first call as four failed transactions, not four missing results."""
    dest = lab / 'reports' / f'ledger-{checkpoint.parent.name}-{checkpoint.stem}.json'
    if dest.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a fresh, frozen checkpoint')
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    data = groups()
    starts = [case for group in data for case in (group[0], group[-1])]
    decisions = predict(model, tokenizer, starts)
    totals, rows, followups, parents = Counter(), [], [], []
    for i, (initial, *variants, supplied) in enumerate(data):
        first, known = decisions[2 * i:2 * i + 2]
        rows.append({'first': observation(initial, first), 'known': observation(supplied, known), 'answers': []})
        totals.update(n=1, exact=outcome(initial, first), known=outcome(supplied, known), wasted=known.called)
        if outcome(initial, first):
            for case in variants:
                user, _, record = case['messages']
                followups.append({**case, 'messages': [user, first.response, record]})
                parents.append(rows[-1])
    for case, turn, parent in zip(followups, predict(model, tokenizer, followups), parents, strict=True):
        parent['answers'].append(observation(case, turn))
        totals.update(answered=1, correct=outcome(case, turn), repeated=turn.called, planned=bool(turn.visible_start))
    for row in rows:
        complete = len(row['answers']) == 4 and all(answer['ok'] for answer in row['answers'])
        totals.update(quartets=complete, joint=complete and row['known']['ok'])
    report = {'sha256': _sha256(checkpoint), 'panel': sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
              'total': totals, 'rows': rows}
    with dest.open('x') as stream:
        json.dump(report, stream)
    print('LEDGER', dest, totals, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    for path in args.checkpoints:
        evaluate(args.lab, path)
