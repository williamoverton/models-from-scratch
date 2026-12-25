"""Matched field selection and fact checks over supplied records and offline replies."""

import json
from random import Random

# Each row supplies interchangeable values and pairs of equivalent field names.
# Use the same pool for every column so the type cannot identify the answer.
_DOMAINS = {
    'train': (
        ('station', range(10, 100), ('arrival platform', 'inbound platform'),
         ('departure platform', 'outbound platform'), ('reserve platform', 'backup platform')),
        ('warehouse', range(100, 1000), ('packing room', 'packing room number'),
         ('storage room', 'stock room'), ('dispatch room', 'shipping room')),
        ('club', ('Nina', 'Omar', 'Iris', 'Leo', 'Tia', 'Sam', 'Max', 'Ben', 'Rosa', 'Kai', 'Jo', 'Ava'),
         ('captain', 'team captain'), ('coach', 'trainer'), ('treasurer', 'finance officer')),
        ('hotel', ('Rome', 'Paris', 'Leeds', 'York', 'Lima', 'Oslo', 'Boston', 'Perth', 'Milan', 'Tokyo', 'Cork', 'Bath'),
         ('head office city', 'headquarters city'), ('branch city', 'local office city'),
         ('supplier city', 'vendor city')),
        ('kit', ('blue', 'red', 'green', 'gold', 'silver', 'black', 'pink', 'white', 'brown', 'orange', 'teal', 'purple'),
         ('case color', 'box color'), ('strap color', 'band color'), ('label color', 'tag color')),
    ),
    'dev': (
        ('theater', range(110, 990), ('adult price', 'adult rate'),
         ('child price', 'child rate'), ('student price', 'student rate')),
        ('museum', range(12, 98), ('art gallery', 'painting gallery'),
         ('fossil gallery', 'fossil hall'), ('sculpture gallery', 'sculpture hall')),
        ('magazine', ('Ruth', 'Eden', 'Gus', 'Paul', 'Mia', 'Vera', 'Nico', 'Hugh', 'Beth', 'Zoe', 'Alex', 'Dan'),
         ('editor', 'chief editor'), ('illustrator', 'artist'), ('writer', 'author')),
        ('cafe', ('apple', 'pear', 'peach', 'plum', 'lime', 'mango', 'fig', 'melon', 'cherry', 'grape', 'kiwi', 'lemon'),
         ('juice flavor', 'juice variety'), ('pie filling', 'pie fruit'), ('jam flavor', 'jam fruit')),
        ('farm', ('oak', 'pine', 'elm', 'cedar', 'ash', 'birch', 'maple', 'willow', 'fir', 'spruce', 'beech', 'poplar'),
         ('north tree', 'northern tree'), ('south tree', 'southern tree'), ('east tree', 'eastern tree')),
    ),
}
_NAMES = {
    'train': ('River', 'Sunset', 'Lake', 'Star', 'Hill', 'Spring', 'Bay', 'Park', 'Stone', 'Cloud', 'Forest', 'Wind'),
    'dev': ('Pearl', 'Harbor', 'Meadow', 'Dawn', 'Ridge', 'Moon', 'Crown', 'Bridge', 'Valley', 'Rain', 'Cliff', 'Summit'),
}


def _catalog(rng, train, source, domain, names):
    """Build an inert lookup over the named rows, or a visible but unused catalog."""
    if source == 'plain':
        return [], None
    stems = 'get find list show fetch' if train else 'scan load pull view open'
    handles = [f'{stem}_{rng.randrange(1000)}' for stem in rng.sample(stems.split(), 2)]
    tools = []
    call = None
    if source in ('reply', 'both', 'relevant'):
        keys = ['name'] if len(names) == 1 else ['first', 'second']
        args = dict(zip(keys, names))
        rng.shuffle(keys)
        action = rng.choice(('Look up', 'Return', 'Find') if train else ('Retrieve', 'Read'))
        tools.append({'name': handles[0], 'parameters': keys,
                      'description': f'{action} {domain} records by name.'})
        call = {'name': handles[0], 'arguments': [args[key] for key in keys]}
    if source in ('both', 'irrelevant') or (source == 'reply' and rng.randrange(2)):
        tools.append({'name': handles[1], 'parameters': ['city'],
                      'description': 'Get city weather.' if train else 'List parks in a city.'})
    rng.shuffle(tools)
    return tools, call


def _render(rows, style):
    """Keep the row and field insertion order in every representation."""
    if style == 'json':
        return json.dumps(rows)
    if style == 'dict':
        return str(rows)
    if style == 'pipes':
        return ' ; '.join(name + ' | ' + ' | '.join(f'{k}={v}' for k, v in fields.items())
                          for name, fields in rows.items())
    return ' '.join(f"{name}'s {key} is {value}." for name, fields in rows.items()
                    for key, value in fields.items())


def group(split: str, index: int) -> list[dict]:
    """Draw one scene, then change only order, requested property or one fact."""
    if split not in _DOMAINS:
        raise ValueError('Expected train or dev')
    rng = Random(f'cf_evidence:{split}:{index}')
    train = split == 'train'
    domain, pool, *aliases = rng.choice(_DOMAINS[split])
    names = rng.sample(_NAMES[split], rng.choice((1, 1, 2)))
    subject = rng.choice(names)
    labels = [rng.sample(pair, 2) for pair in rng.sample(aliases, rng.randint(2, 3))]
    fields = [label for label, _ in labels]
    wording = {label: rng.choice((label, alias)) for label, alias in labels}
    key, other = rng.sample(fields, 2)
    values = rng.sample(pool, len(fields) * len(names) + 1)
    replacement = values.pop()
    rows = {name: {field: values.pop() for field in fields} for name in names}
    original = rows[subject][key]
    style = rng.choice(('json', 'dict', 'pipes', 'sentence', 'sentence'))
    source = rng.choice(('plain', 'plain', 'reply', 'reply', 'relevant', 'both', 'irrelevant'))
    tools, call = _catalog(rng, train, source, domain, names)
    heading = f"{domain.title()} records for {' and '.join(names)}"
    template = rng.choice((
        'What is the {} for {}? Value only.', 'Give just the {} for {}.',
        'I need the {} for {}. Reply with the value alone.',
    ) if train else (
        'Report the {} of {}. No other text.', 'Return only the {} listed for {}.',
    ))
    question = template.format(wording[key], subject)
    alternate = template.format(wording[other], subject)
    read, check = ('read', 'check') if train else ('extract', 'verify')

    # Thresholds and initials test selection without a whole-value match in the question.
    probe = (original, replacement)[index % 2]
    if isinstance(original, int) and rng.randrange(2):
        cutoff = rng.randrange(*sorted((original, replacement)))
        relation = 'above' if train else 'greater than'
        if probe <= cutoff:
            relation = 'at most' if train else 'no more than'
        predicate = f'{relation} {cutoff}'
    elif isinstance(original, str) and original[0] != replacement[0] and rng.randrange(2):
        predicate = f'a word starting with {probe[0]}' if train else f'a name or word beginning with {probe[0]}'
    else:
        predicate = f'exactly {probe}' if train else f'equal to {probe}'
    judge = rng.choice((
        'Is the {} for {} {}? YES or NO only.', 'For {1}, is the {0} {2}? Answer YES or NO.',
    ) if train else (
        'Is {1}\'s {0} {2}? Reply YES or NO only.', 'True or false: the {} of {} is {}. Give YES or NO.',
    )).format(wording[key], subject, predicate)

    base = _render(rows, style)
    reversed_text = _render({name: {k: rows[name][k] for k in reversed(fields)}
                             for name in reversed(names)}, style)
    rows[subject][key] = replacement
    changed = _render(rows, style)

    def example(task, request, answer, text=base, field=key, operation=read):
        if source == 'reply':
            messages = [{'role': 'user', 'content': f'{heading}. {request}'},
                        {'role': 'assistant', 'tool_call': call}, {'role': 'tool', 'content': text}]
        else:
            messages = [{'role': 'user', 'content': f'{heading}: {text} {request}'}]
        return {'task': task, 'tools': tools, 'messages': messages,
                'target': {'role': 'assistant', 'content': str(answer)},
                'plan': f'{operation} {subject} {field}'}

    return [
        example('read', question, original),
        example('reorder', question, original, reversed_text),
        example('change', question, replacement, changed),
        example('other', alternate, rows[subject][other], field=other),
        example('judge', judge, 'YES' if probe == original else 'NO', operation=check),
        example('opposite', judge, 'YES' if probe == replacement else 'NO', changed, operation=check),
    ]
