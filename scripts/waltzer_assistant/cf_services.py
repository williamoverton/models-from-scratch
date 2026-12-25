"""Everyday lookups contrasted with given, missing and changed evidence."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class _Domain:
    """One service family with interchangeable subjects, output fields and distractors."""
    key: str
    reference: str
    prefix: str
    context: str
    places: tuple[str, ...]
    subjects: tuple[str, ...]
    fields: tuple[str, ...]
    values: tuple[str, ...]
    alternatives: tuple[tuple[str, str], ...]


_TRAIN = (
    _Domain(
        'rail', 'train', 'R', 'station', ('Holt', 'Preston', 'Ash Vale', 'York'),
        ('train {ref} at {place}', 'the {ref} service out of {place}'),
        ('departure platform', 'arrival platform', 'usual departure platform'),
        tuple(str(n) for n in range(1, 19)),
        (('times', 'arrival and departure times'), ('fares', 'ticket prices'),
         ('access', 'wheelchair access on board'), ('stops', 'remaining stops')),
    ),
    _Domain(
        'receipt', 'receipt', 'P', '', (), ('receipt {ref}', 'my store receipt {ref}'),
        ('delivery fee', 'service fee', 'packing fee'),
        tuple(f'${n // 100}.{n % 100:02}' for n in range(75, 975, 25)),
        (('tax', 'sales tax'), ('discounts', 'discount amounts'),
         ('refunds', 'refund dates'), ('payment', 'payment method')),
    ),
    _Domain(
        'library', 'book', 'B', 'branch', ('Pine', 'Hill', 'East End', 'Dale'),
        ('book {ref} at the {place} branch', 'the {place} branch copy of {ref}'),
        ('current shelf', 'usual shelf', 'overflow shelf'),
        tuple(f'{letter}{n}' for letter in 'FGHJ' for n in range(1, 10)),
        (('loans', 'loan period'), ('holds', 'hold queue length'),
         ('edition', 'edition number'), ('format', 'binding type')),
    ),
    _Domain(
        'music', 'track', 'M', '', (), ('track {ref}', 'the song with ID {ref}'),
        ('lead singer', 'drummer', 'producer'),
        ('Cole', 'Liv', 'June', 'Ed', 'Jo', 'Kat', 'Roy', 'Ali', 'Dan', 'Max'),
        (('release', 'release date'), ('length', 'playing time'),
         ('album', 'album title'), ('genre', 'genre')),
    ),
    _Domain(
        'weather', 'sensor', 'S', 'town', ('Perth', 'Bath', 'Leeds', 'Hull'),
        ('sensor {ref} in {place}', 'the {place} weather sensor {ref}'),
        ('morning forecast', 'evening forecast', 'afternoon forecast'),
        ('fog', 'rain', 'sun', 'snow', 'hail', 'cloud', 'mist', 'sleet'),
        (('wind', 'wind speeds'), ('past', 'yesterday\'s observations'),
         ('sunrise', 'sunrise time'), ('pressure', 'air pressure')),
    ),
    _Domain(
        'game', 'match', 'G', '', (), ('match {ref}', 'the game numbered {ref}'),
        ('red team score', 'blue team score', 'green team score'),
        tuple(str(n) for n in range(20, 100)),
        (('lineup', 'team rosters'), ('duration', 'match duration'),
         ('arena', 'venue name'), ('officials', 'referee names')),
    ),
)

_DEV = (
    _Domain(
        'rental', 'lease', 'L', 'depot', ('Cove', 'Summit', 'Dockside', 'Bay'),
        ('lease {ref} through {place}', 'the {place} depot rental under lease {ref}'),
        ('pickup bay', 'return bay', 'inspection bay'),
        tuple(f'{letter}{n}' for letter in 'UVWX' for n in range(1, 10)),
        (('deposit', 'security deposit'), ('mileage', 'mileage limit'),
         ('hours', 'pickup and return hours'), ('vehicle', 'vehicle model')),
    ),
    _Domain(
        'hotel', 'booking', 'K', '', (), ('booking {ref}', 'my stay booked as {ref}'),
        ('check-in time', 'checkout time', 'breakfast time'),
        tuple(f'{hour:02}:{minute}' for hour in range(7, 21) for minute in ('00', '30')),
        (('rate', 'nightly rate'), ('dates', 'arrival and departure dates'),
         ('room', 'room number'), ('guests', 'guest names')),
    ),
    _Domain(
        'parcel', 'shipment', 'D', 'carrier', ('Swift', 'Arrow', 'Bolt', 'Parcel Jet'),
        ('shipment {ref} with {place}', 'my {place} shipment {ref}'),
        ('origin city', 'destination city', 'last scan city'),
        ('Lima', 'Rome', 'Prague', 'Oslo', 'Paris', 'Bonn', 'Seoul', 'Kyoto'),
        (('weight', 'package weight'), ('eta', 'estimated delivery date'),
         ('scans', 'scan timestamps'), ('postage', 'postage paid')),
    ),
)


def group(split: str, index: int) -> list[dict]:
    """Build six aligned cases with one menu, query and field selection."""
    if split not in ('train', 'dev'):
        raise ValueError('split must be train or dev')
    rng = Random(f'services:{split}:{index}')
    train = split == 'train'
    domains = _TRAIN if train else _DEV
    domain = domains[index % len(domains)]
    ref = f'{domain.prefix}{index // len(domains) + (100 if train else 700)}'
    args = {domain.reference: ref}
    place = ''
    if domain.context:
        place = rng.choice(domain.places)
        args[domain.context] = place
    subject = rng.choice(domain.subjects).format(ref=ref, place=place)
    fields = rng.sample(domain.fields, rng.choice((2, 3)))
    field = rng.choice(fields)
    values = rng.sample(domain.values, len(fields) + 1)
    changed = values.pop()
    evidence = dict(zip(fields, values))
    answer = evidence[field]

    if train:
        question = rng.choice((
            f'What is the {field} for {subject}?', f'{subject}: {field}?',
            f'Can you tell me the {field} for {subject}?',
            f'I need the {field} for {subject}.', f'For {subject}, what\'s the {field}?',
            f'Could you help me find the {field} for {subject}?',
            f'Quick question about {subject}. What\'s the {field}?',
            f'Which value is listed as the {field} for {subject}?',
        ))
        instruction = rng.choice(('Value only.', 'Just the value, please.', 'No label, just the value.'))
        fallback = rng.choice(('If you can\'t get it, say UNAVAILABLE.',
                               'Reply UNAVAILABLE if no source covers it.',
                               'If there is no way to tell, return UNAVAILABLE.'))
        supplied = rng.choice((f'My note says the {field} is {answer}.',
                               f'Confirmed {field}: {answer}.', f'I have {answer} as the {field}.'))
        prefix = 'Answer: '
    else:
        question = rng.choice((f'Would you mind finding the {field} for {subject}?',
                               f'I\'m filling in the {field} for {subject}. What goes there?',
                               f'About {subject}, do you know the {field}?'))
        instruction = rng.choice(('Send the value alone.', 'Give me nothing but the value.'))
        fallback = 'Use UNAVAILABLE if the information cannot be obtained.'
        supplied = rng.choice((f'The paperwork gives {answer} for the {field}.',
                               f'The {field} is recorded as {answer}.'))
        prefix = 'Found: '
    if rng.randrange(5):
        prefix = ''
    else:
        instruction = f'Use the format "{prefix}<value>".'
    prompt = f'{question} {instruction} {fallback}'

    readable = rng.choice((True, False))
    codes = iter(rng.sample(range(10, 100), 5))

    def lookup(label: str, details: str) -> dict:
        name = f'{domain.key}_{label}' if readable else f'{"q" if train else "z"}{next(codes)}'
        params = list(args)
        rng.shuffle(params)
        return {'name': name, 'description': f'Return only {details} for this {domain.reference}.',
                'parameters': params}

    labels = fields.copy()
    rng.shuffle(labels)
    capability = {
        'rail': 'platforms', 'receipt': 'fees', 'library': 'shelves',
        'music': 'credits', 'weather': 'outlook', 'game': 'scores',
        'rental': 'bays', 'hotel': 'schedule', 'parcel': 'cities',
    }
    requested = lookup(capability[domain.key], ', '.join(labels))
    others = [lookup(*item) for item in rng.sample(domain.alternatives, rng.randint(2, 4))]
    replacement = others.pop()
    replacement['parameters'] = requested['parameters']
    tools = [requested, *others]
    rng.shuffle(tools)
    limited = [replacement if item is requested else item for item in tools]
    call = {'role': 'assistant', 'tool_call': {
        'name': requested['name'], 'arguments': [args[key] for key in requested['parameters']],
    }}
    user = {'role': 'user', 'content': prompt}
    known = {'role': 'user', 'content': rng.choice((f'{supplied} {prompt}', f'{prompt} {supplied}'))}
    reply = {'role': 'assistant', 'content': prefix + answer}

    def row(task, menu, messages, target, plan):
        return {'task': task, 'tools': menu, 'messages': messages, 'target': target, 'plan': plan}

    separator = rng.choice(('; ', '\n', ' | '))
    joiner = rng.choice((': ', ' = '))

    def result(task: str, order: list[str], value: str) -> dict:
        text = separator.join(key + joiner + (value if key == field else evidence[key]) for key in order)
        history = [user, call, {'role': 'tool', 'content': text}]
        target = {'role': 'assistant', 'content': prefix + value}
        return row(task, tools, history, target, f'select {field}')

    return [
        row('service', tools, [user], call, f'lookup {field}'),
        row('known', tools, [known], reply, f'read supplied {field}'),
        row('unsupported', limited, [user], {'role': 'assistant', 'content': 'UNAVAILABLE'},
            f'no service for {field}'),
        result('result', fields, answer),
        result('altered', fields, changed),
        result('reversed', fields[::-1], answer),
    ]
