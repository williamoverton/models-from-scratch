"""Compare two tokenizations of identical clarification text on changing signatures.

uv run --locked python scripts/waltzer_assistant/cf_route_keys.py "$fork" prepare
uv run --locked python scripts/waltzer_assistant/cf_route_keys.py "$fork" score CHECKPOINT ...
"""

import argparse
import json
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

import cf_route
import cf_route_services
import required_fields
from cf_plan import _checked, _key, lesson, prefix
from cf_route_score import _score
from cf_subtotal import _operands
from lesson_plan import Plan
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256


def _call(tool, values):
    """Build the exact declared action, independent of the user's word order."""
    return {'role': 'assistant', 'tool_call': {'name': tool['name'],
            'arguments': [values[k] for k in tool['parameters']]}}


def _contrast(menu, target, values, present, messages, decoy, pair):
    """Identical messages; narrow either the requested function or a distractor."""
    missing, = values.keys() - {present}
    question = {'role': 'assistant', 'content': f'Which {missing}?'}
    # Half the menus change every signature. In the harder version the same
    # number of options remain callable, but which one is callable changes.
    if decoy is None:
        wide = menu
        short = [dict(tool, parameters=[present]) for tool in menu]
    else:
        wide = [dict(tool, parameters=[present]) if tool is decoy else tool for tool in menu]
        short = [dict(tool, parameters=[present]) if tool is target else tool for tool in menu]
    common = {'messages': messages, 'pair': pair}
    return [
        {**common, 'task': 'ask', 'tools': wide, 'target': question, 'missing': missing},
        {**common, 'task': 'narrow', 'tools': short, 'target': _call(dict(target, parameters=[present]), values)},
    ]


def _lesson(rng, index, domains):
    """Two one-argument requests that are each sufficient in just one of two menus."""
    a, b, fields = rng.choice(domains)
    values = {a: required_fields._value(rng, a), b: required_fields._value(rng, b)}
    while values[a] == values[b]:
        values[b] = required_fields._value(rng, b)
    wanted = rng.choice(fields)
    names = rng.sample(range(11, 99), len(fields))
    template = rng.choice(('Get the {}.', 'Find the latest {}.', 'Read {} from the report.'))
    menu = [{'name': f'op_{n}', 'parameters': rng.sample([a, b], 2), 'description': template.format(metric)}
            for n, metric in zip(names, fields, strict=True)]
    target = menu[fields.index(wanted)]
    rng.shuffle(menu)
    others = [t for t in menu if t is not target]
    query = rng.choice(('What is the {metric} for {data}?', 'Give me the {metric}. {data}.',
                        'For {data}, could you get the {metric}?', 'How about the {metric}? I have {data}.'))
    shape = rng.choice(('{} {}', '{}: {}', 'the {} is {}', '{}={}'))
    pair = f'keys-{index}'

    def request(*keys):
        """Vary the provided keys without adding a cue for follow-up questions."""
        data = ', '.join(shape.format(key, values[key]) for key in keys)
        return {'role': 'user', 'content': query.format(metric=wanted, data=data)}

    rows = []
    for present in rng.sample([a, b], 2):
        decoy = rng.choice(others) if rng.randrange(2) else None
        rows.extend(_contrast(menu, target, values, present, [request(present)], decoy, pair))
    first = rows[0]
    reply = {'role': 'user', 'content': values[first['missing']]}
    complete = _call(target, values)
    rows.append({'task': 'follow', 'pair': pair, 'tools': first['tools'], 'target': complete,
                 'messages': [*first['messages'], first['target'], reply]})
    rows.append({'task': 'call', 'pair': pair, 'tools': menu, 'target': complete,
                 'messages': [request(*rng.sample([a, b], 2))]})
    return rows


def diagnostic():
    """Change just the declarations on the same incomplete two-field development requests."""
    for i in range(64):
        full, partial, *_ = cf_route_services.group('dev', i)
        tool_call = full['target']['tool_call']
        menu = full['tools']
        target, = [t for t in menu if t['name'] == tool_call['name']]
        values = dict(zip(target['parameters'], tool_call['arguments'], strict=True))
        present, = values.keys() - {partial['missing']}
        decoy = next(t for t in menu if t is not target)
        for tag, other in (('uniform', None), ('mixed', decoy)):
            yield from _contrast(menu, target, values, present, partial['messages'], other, f'{tag}-{i}')


def _variants(tokenizer, rows, held, seen):
    """Only the question's word boundary changes; inference and the visible text stay fixed."""
    _, normal = cf_route._batch(tokenizer, rows, held, seen)
    copyable = normal.copy()
    for i, case in enumerate(rows):
        if case['task'] != 'ask':
            continue
        # The parameter appears after a control, not after a space. Give the space
        # its own ID so the bare parameter can be copied without changing the reply.
        output = (tokenizer.encode('Which ') + tokenizer.encode(case['missing']) + tokenizer.encode('?')
                  + [tokenizer.control_token_ids['<END_OF_DOCUMENT>']])
        _checked(tokenizer, case, output)
        copyable[i] = lesson(prefix(tokenizer, case), output)
    return normal, copyable


def prepare(lab):
    """Fork the six-thousand-update selective run and preserve its other four-way skills."""
    source = lab / 'broad-direct.jsonl'
    info = json.loads(source.with_suffix('.json').read_bytes())
    path = lab / 'base/tokenizer.json'
    if _sha256(source) != info['sha256'] or _sha256(path) != info['tokenizer']:
        raise ValueError('Changed parent curriculum or tokenizer')
    tokenizer = Tokenizer.load(path)
    held = {_key(prefix(tokenizer, row)) for row in cf_route.development()}
    held.update(_key(prefix(tokenizer, row)) for row in diagnostic())
    reserved = {row['missing'] for row in cf_route.development() if row['task'] == 'ask'}
    domains = [entry for entry in required_fields._SCENES if set(entry[:2]).isdisjoint(reserved)]
    pool = list(_operands({0, 1, 2}))
    rng = Random(9346)
    seen = {}
    with source.open() as replay, ExitStack() as stack:
        normal, copyable = (Plan(lab, 'keys-' + suffix, stack) for suffix in ('normal', 'copy'))
        remaining = islice(replay, 15800, None)
        for i in range(400):
            draws = list(cf_route.groups('train', 900 + i, rng.choice(pool)))
            draws.extend(('signature', _lesson(rng, j, domains)) for j in (2 * i, 2 * i + 1))
            draws.extend([None] * 4)
            rng.shuffle(draws)
            for draw in draws:
                if draw is None:
                    family, batch = json.loads(next(remaining))
                    normal.add(family, batch)
                    copyable.add(family, batch)
                else:
                    family, cases = draw
                    a, b = _variants(tokenizer, cases, held, seen)
                    normal.add('keys_' + family, a, shared=False)
                    copyable.add('keys_' + family, b, shared=False)
        normal.finish()
        copyable.finish()
    print('SIGNATURES', len(seen), 'unique training prompts;', len(domains), 'two-key domains')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    tasks = parser.add_subparsers(dest='action', required=True)
    tasks.add_parser('prepare')
    tasks.add_parser('score').add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.lab)
    else:
        dataset = list(diagnostic())
        for checkpoint in args.checkpoints:
            _score(args.lab, checkpoint, 'signatures', dataset)
