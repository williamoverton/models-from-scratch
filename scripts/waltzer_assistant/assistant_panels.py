"""Build fixed, local development panels for score_assistant.py; no model is loaded here."""

import json
import re
from collections import defaultdict
from itertools import islice
from random import Random

import reason_lessons
import tool_lessons
import transfer_panel
from answer_formats import instruction_cases
from foundation_data import turns
from lesson_plan import BUNDLE
from simple_cases import cases
from tool_calling.prepare_data import _sha256
from tool_calling.validation import _evenly_spaced

NUMBER = re.compile(r'\$?\d+(?:[.:]\d+)*')
LOOKUPS = {'portable_stock', 'dispatch_cutoff', 'expedite_fee', 'delivery_days', 'packaging_cost',
           'quote', 'weight_limit', 'fare', 'monthly_pass', 'ticket_validity'}


def _public(lab, split):
    """Balance labels after removing repeated passages, including those in the training pool."""
    pool = lab / 'pool'
    metadata = json.loads((pool / 'manifest.json').read_bytes())['pools']

    def examples(part, name):
        path = pool / f'{part}-{name}.jsonl'
        if _sha256(path) != metadata[path.name]['sha256']:
            raise ValueError(f'Changed public panel: {path}')
        with path.open() as data:
            for case in map(json.loads, data):
                yield case['messages'][0]['content'].rsplit('\n', 2)[0], case

    for names in (('yes', 'no'), ('span', 'missing')):
        seen = {p for name in names for p, _ in examples('train', name)}
        for name in names:
            count = 0
            for passage, case in examples(split, name):
                if passage not in seen:
                    seen.add(passage)
                    yield ('boolq' if name in ('yes', 'no') else name), case
                    count += 1
                    if count == 96:
                        break
            if count != 96:
                raise ValueError(f'Only {count} distinct {name} passages')


def panels(lab, split):
    """Separate familiar task structures from independently worded transfer questions."""
    for i, example in enumerate(cases(split)):
        kind = example['kind']
        case = turns(kind, example['turns'])
        case['execution']['pair_id'] = example['pair']
        yield kind, case
        if kind != 'dialogue':
            menu = tool_lessons.lesson(split, 'ordered', i)['tools']
            yield 'irrelevant-' + kind, {**case, 'tools': menu}
    for item in instruction_cases(split):
        if item['variant'] in ('upper', 'order'):
            target = item['labels'][int(not item['positive'])]
            case = turns('literal', [(item['prompt'], target)])
            case['execution']['pair_id'] = item['kind'] + str(item['pair'])
            yield 'literal-' + item['variant'], case
    for family in ('tracking', 'arithmetic', 'logic'):
        for index in range(128):
            yield family, reason_lessons.lesson(split, family, index)
    for family in ('lookup', 'ordered', 'decline'):
        for index in range(96):
            case = tool_lessons.lesson(split, family, index)
            mode = case['execution']['task_id'].split(':')[-2]
            yield mode, case
    for case in transfer_panel.cases(split):
        yield 'transfer-' + case['execution']['schema_id'], case
    yield from _public(lab, split)


def v3_cases():
    """Keep the previous 100 lookup pairs and 60 non-dashboard draws per schema fixed."""
    path = BUNDLE / 'structured/validation.jsonl'
    if _sha256(path) != '643cd6146cefd3251f88ea6a9e62b6836ff5e7caef76db6bf2f80ebb69084352':
        raise ValueError('The v3 holdout changed')
    with path.open() as stream:
        rows = list(map(json.loads, stream))
    schemas = defaultdict(list)
    tasks = defaultdict(list)
    for i, case in enumerate(rows):
        meta = case['execution']
        schema = meta['schema_id']
        schemas[schema].append(i)
        tasks[schema, meta['task_id']].append(i)
    fixed = {i for group in schemas.values() for i in _evenly_spaced(group, 5)}
    for ids in schemas.values():
        group = [i for i in ids if i not in fixed]
        for i in _evenly_spaced(group, 60):
            case = rows[i]
            yield 'v3', i, case
            if len(case['tools']) > 1:
                yield 'reversed', i, {**case, 'tools': case['tools'][::-1]}
    rng = Random(42)
    for (_, task), ids in sorted(tasks.items()):
        if task not in LOOKUPS:
            continue
        values = sorted({rows[i]['messages'][2]['content'] for i in ids})
        unique = {}
        for i in ids:
            messages = rows[i]['messages']
            value = messages[2]['content']
            if i not in fixed and NUMBER.fullmatch(value) and NUMBER.findall(messages[-1]['content']) == [value]:
                unique.setdefault(messages[0]['content'], i)
        for i in rng.sample(list(unique.values()), 10):
            case = rows[i]
            question, call, result = islice(case['messages'], 3)
            v = result['content']
            choices = [x for x in values if x != v and NUMBER.fullmatch(x) and x not in question['content']
                       and x.startswith('$') == v.startswith('$') and (':' in x) == (':' in v)]
            yield 'value', i, case
            changed = {**result, 'content': rng.choice(choices)}
            yield 'changed', i, {**case, 'messages': [question, call, changed, *case['messages'][3:]]}
