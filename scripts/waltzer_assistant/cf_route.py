"""Teach the same request with different evidence, both in user text and after a lookup.

uv run --locked python scripts/waltzer_assistant/cf_route.py "$fork"
Start each arm from ledger-subtotal/step-3000.pt. No inference rule chooses the action.
"""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import islice, product
from pathlib import Path
from random import Random

import cf_route_services
from cf_plan import _checked, _key, completion, lesson, operation, prefix
from cf_subtotal import _operands
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

# (identifier, quantity, increase, decrease). Development changes nouns and phrasings.
_TRAIN = (
    ('shop', 'coats', 'received', 'sold'), ('box', 'buttons', 'gained', 'lost'),
    ('yard', 'cars', 'took in', 'sent out'), ('hall', 'visitors', 'admitted', 'let out'),
    ('school', 'students', 'enrolled', 'lost'), ('stable', 'horses', 'bought', 'sold'),
    ('wallet', 'coins', 'gained', 'lost'), ('warehouse', 'crates', 'received', 'shipped'),
    ('club', 'members', 'added', 'removed'), ('bus', 'riders', 'picked up', 'dropped off'),
    ('store', 'orders', 'accepted', 'cancelled'), ('gallery', 'paintings', 'put up', 'took down'),
    ('lot', 'bikes', 'added', 'removed'), ('team', 'points', 'earned', 'spent'),
    ('fleet', 'vans', 'acquired', 'sold'), ('stand', 'hats', 'put out', 'sold'),
    ('resort', 'reservations', 'accepted', 'cancelled'), ('station', 'buses', 'received', 'dispatched'),
)
_DEV = (
    ('theatre', 'tickets', 'acquired', 'gave away'), ('ranch', 'sheep', 'bought', 'sold'),
    ('inn', 'guests', 'checked in', 'checked out'), ('garden', 'vines', 'planted', 'removed'),
    ('office', 'cases', 'opened', 'closed'), ('locker', 'boots', 'received', 'sent away'),
)


def _text(content):
    """Build a literal assistant reply with no surrounding prose."""
    return {'role': 'assistant', 'content': str(content)}


def _world(rng, numbers, dev):
    """Bind a fresh identifier and operation to a shuffled menu of plausible alternatives."""
    start, a, b = numbers
    field, unit, up, down = rng.choice(_DEV if dev else _TRAIN)
    code = rng.choice('ZW' if dev else 'BCFLNV') + str(rng.randrange(100, 10000))
    ref = f'{field} {code}'
    capabilities = [f'Read the {unit} count and any changes for a {field}.',
                    f'Find the daily limit for {unit} at a {field}.',
                    f'Return the name of the {field} manager.', f'Get the opening date of the {field}.']
    if dev:
        capabilities[0] = f'Fetch the latest {unit} record by {field}, including movements.'
    handles = rng.sample(range(10, 99), rng.randint(2, 4))
    stem = 'fetch' if dev else rng.choice(('r', 'op_', 'check_', 'fn_'))
    tools = [{'name': f'{stem}{h}', 'description': capabilities[i], 'parameters': [field]}
             for i, h in enumerate(handles)]
    call = {'role': 'assistant', 'tool_call': {'name': tools[0]['name'], 'arguments': [code]}}
    rng.shuffle(tools)
    request, first = rng.choice((('How many {u} does {r} have now?', 'How many {u} did {r} have at the start?'),
                                 ('What is the final count of {u} for {r}?', 'What is the opening count of {u} for {r}?'),
                                 ('Give the current total of {u} for {r}.', 'Give the original total of {u} for {r}.')))
    instruction = rng.choice((' Just the number.', ' Answer in digits.', ' Only return the count.'))
    if dev:
        request, first = 'For {r}, what is the new total of {u}?', 'For {r}, what was the initial total of {u}?'
        instruction = ' One number only.'
    question = (request + instruction).format(u=unit, r=ref)
    initial = (first + instruction).format(u=unit, r=ref)
    opening = rng.choice((f'The {ref} began with {start} {unit}', f'Opening count: {start} {unit}',
                          f'At first there were {start} {unit}', f'{field.capitalize()} {code} had {start} {unit}'))
    style = rng.randrange(4)
    if dev:
        opening, style = f'The starting figure was {start} {unit}', rng.choice((0, 3))
    x, y = (rng.choice((v, -v)) for v in (a, b))

    def record(changes):
        """Hold the sentence pattern constant while changing the movement signs."""
        events = [f'{up if v > 0 else down} {abs(v)}' for v in changes]
        if style == 0:
            return opening + '. It ' + ', then '.join(events) + '.'
        if style == 1:
            return '; '.join([opening, *events]) + '.'
        if style == 2:
            return opening + '. ' + '. Later, '.join(f'The {field} {e} {unit}' for e in events) + '.'
        return opening + '.\n' + '\n'.join(events) + '.'

    return field, unit, code, tools, call, question, initial, record, (start, x, y)


def _subtotal(start, x, y):
    """Carry the first updated count into the second operation."""
    return f'{start}{x:+}={start + x};{start + x}{y:+}'


def groups(split, index, numbers):
    """Cross speaker, number of changes, availability and missing arguments in three batches."""
    rng = Random(f'route:{split}:{index}')
    dev = split == 'dev'
    field, unit, code, menu, call, question, initial, record, (start, x, y) = _world(rng, numbers, dev)
    before = rng.choice((True, False))
    header = rng.choice(('', 'Note: ', 'Report: ')) if not dev else 'Entry: '
    # No menu, an unrelated menu and the matching menu must all permit a local answer.
    user_tools = rng.choice(([], [], menu, [t for t in menu if t['name'] != call['tool_call']['name']]))

    def grounded(task, ask, changes, value, tool):
        """Use the same facts and question whether present in the request or an observation."""
        facts = header + record(changes)
        if tool:
            history = [{'role': 'user', 'content': ask}, call, {'role': 'tool', 'content': facts}]
        else:
            content = f'{facts} {ask}' if before else f'{ask} {facts}'
            history = [{'role': 'user', 'content': content}]
        case = {'task': task, 'tools': menu if tool else user_tools, 'messages': history, 'target': _text(value)}
        if task == 'two':
            case['plan'] = _subtotal(start, *changes)
        return case

    for speaker in ('user', 'tool'):
        tool = speaker == 'tool'
        rows = [grounded('two', question, (i, j), start + i + j, tool)
                for i, j in product((x, -x), (y, -y))]
        rows += [grounded('one', question, (x,), start + x, tool),
                 grounded('read', initial, (x, y), start, tool)]
        yield speaker, [{**row, 'pair': f'{speaker}-{split}-{index}'} for row in rows]

    # An independent scene prevents an identical request from receiving two labels.
    field, unit, code, menu, call, question, initial, record, (start, x, y) = _world(rng, numbers, dev)
    user = {'role': 'user', 'content': question}
    incomplete = {'role': 'user', 'content': question.replace(f'{field} {code}', f'the {field}')}
    ask = _text(f'Which {field}?')
    supply = rng.choice((code, f'The {field} is {code}.', f'Use {code}.'))
    value = start + x + y
    known = f'The current count is {value} {unit}.' if not dev else f'Latest figure: {value} {unit}.'
    movements = record((x, y))
    result = rng.choice((known, movements))

    def supplied(task, facts, number):
        """Only the evidence changes; the lookup remains available throughout."""
        content = f'{facts} {question}' if before else f'{question} {facts}'
        return {'task': task, 'messages': [{'role': 'user', 'content': content}], 'target': _text(number)}

    rows = [supplied('read', known, value), supplied('one', record((x,)), start + x),
            {**supplied('two', movements, value), 'plan': _subtotal(start, x, y)},
            {'task': 'call', 'messages': [user], 'target': call, 'result': result, 'answer': str(value)},
            {'task': 'ask', 'messages': [incomplete], 'target': ask, 'missing': field, 'supply': supply}]
    if index % 2:
        rows.append({'task': 'follow', 'messages': [incomplete, ask, {'role': 'user', 'content': supply}],
                     'target': call})
    else:
        row = {'task': 'result', 'messages': [user, call, {'role': 'tool', 'content': result}],
               'target': _text(value)}
        if result == movements:
            row['plan'] = _subtotal(start, x, y)
        rows.append(row)
    yield 'desk', [{**row, 'pair': f'desk-{split}-{index}', 'tools': menu} for row in rows]
    yield 'services', cf_route_services.group(split, index)


def development():
    """Hold out entire number triples, vocabulary and templates from plan generation."""
    numbers = Random(871).sample(list(_operands({3})), 64)
    for i, triple in enumerate(numbers):
        for _, rows in groups('dev', i, triple):
            yield from rows


def _batch(tokenizer, cases, held, labels):
    """Check both complete replies; operational metadata never enters the prompt."""
    direct, think = [], []
    for case in cases:
        prompt = prefix(tokenizer, case)
        key = _key(prompt)
        if key in held:
            raise ValueError('Development prompt in new lessons')
        answer = completion(tokenizer, case['target'])
        _checked(tokenizer, case, answer)
        output = answer
        if 'plan' in case:
            output = operation(tokenizer, case) + answer
            _checked(tokenizer, case, output)
        if labels.setdefault(key, output) != output:
            raise ValueError(f'Contradictory training targets in {case["pair"]}')
        direct.append(lesson(prompt, answer))
        think.append(lesson(prompt, output))
    if len(direct) != BATCH:
        raise ValueError('Expected six related requests per batch')
    return direct, think


def prepare(lab):
    """Freeze direct, selective and rebatched continuations with equal replay exposure."""
    source = lab / 'broad-direct.jsonl'
    info = json.loads(source.with_suffix('.json').read_bytes())
    tokens = lab / 'base/tokenizer.json'
    if _sha256(source) != info['sha256'] or _sha256(tokens) != info['tokenizer']:
        raise ValueError('Changed parent curriculum or tokenizer')
    tokenizer = Tokenizer.load(tokens)
    held = {_key(prefix(tokenizer, case)) for case in development()}
    pool = list(_operands({0, 1, 2}))
    labels, counts = {}, Counter()
    rng, rebatch = Random(126), Random(809)
    with source.open() as replay, ExitStack() as stack:
        direct, selective, shuffled = [Plan(lab, 'route-' + suffix, stack)
                                       for suffix in ('direct', 'think', 'shuffle')]
        # Parent used 8,000 broad updates and 3,600 + 1,800 in its two continuations.
        remaining = islice(replay, 13400, None)
        for block in range(150):
            # Interleave 24 fresh six-way contrasts and 16 untouched replay batches.
            draws = defaultdict(list)
            for i in range(BATCH):
                for name, cases in groups('train', block * BATCH + i, rng.choice(pool)):
                    counts.update(c['task'] for c in cases)
                    draws[name].append(_batch(tokenizer, cases, held, labels))
            # Only the shuffled control takes one row from each scene per update.
            schedule = [None] * 16
            for name, batches in draws.items():
                columns = [rebatch.sample(rows, BATCH) for _, rows in batches]
                for (plain, planned), mixed in zip(batches, zip(*columns, strict=True), strict=True):
                    schedule.append(('route_' + name, plain, planned, mixed))
            rng.shuffle(schedule)
            for draw in schedule:
                if draw is None:
                    family, rows = json.loads(next(remaining))
                    for plan in (direct, selective, shuffled):
                        plan.add(family, rows)
                    continue
                name, plain, planned, mixed = draw
                direct.add(name, plain, shared=False)
                selective.add(name, planned, shared=False)
                shuffled.add(name, mixed, shared=False)
        for plan in (direct, selective, shuffled):
            plan.finish()
    print('ROUTING', len(labels), 'unique new prompts;', len(held), 'dev;', counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
