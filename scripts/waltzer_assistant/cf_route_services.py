"""Offline service requests with matched changes to evidence, arguments and availability."""

from random import Random

# Each service has four interchangeable value slots. No field owns a particular
# value or position, and the fields served by each endpoint change at runtime.
_SERVICES = {
    'train': (
        ('train journey', 'time', ('station', 'York Leeds Bath Derby Exeter Oxford'),
         ('route', 'Red Blue Green Silver Gold Orange'),
         ('boarding time', 'departure time', 'arrival time', 'ticket cutoff')),
        ('swimming pool', 'time', ('pool', 'Brook Dale Quarry Hill Lakeside Orchard'),
         ('day', 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'),
         ('lane swim time', 'club swim time', 'family swim time', 'lesson time')),
        ('bike hire', 'price', ('shop', 'Wheel Spoke Pedal Trail Coast Ridge'),
         ('bike', 'tandem cruiser hybrid folder roadster trike'),
         ('hourly rate', 'daily rate', 'deposit', 'delivery fee')),
        ('cinema', 'price', ('cinema', 'Regal Crown Star Grand Odeon Plaza'),
         ('film', 'Drift Spring Echo Home Waves Summit'),
         ('adult price', 'child price', 'member price', 'student price')),
        ('community class', 'person', ('centre', 'Willow Maple Oak Pine Ash Elm'),
         ('class', 'pottery dance yoga painting sewing chess'),
         ('teacher', 'assistant', 'coordinator', 'receptionist')),
    ),
    'dev': (
        ('parcel collection', 'time', ('depot', 'Stone Moss Fern Birch Reed Cedar'),
         ('carrier', 'Fox Swift Arrow Bolt Flash Zip'),
         ('pickup deadline', 'sorting time', 'dispatch time', 'last dropoff time')),
        ('pet grooming', 'price', ('salon', 'Bubbles Paws Whiskers Tails Scruff Fluff'),
         ('breed', 'poodle beagle corgi collie pug spaniel'),
         ('wash fee', 'trim fee', 'brush fee', 'nail care fee')),
        ('museum tour', 'person', ('museum', 'Anchor Beacon Compass Marble Lantern Globe'),
         ('language', 'French Spanish Italian German Dutch Danish'),
         ('guide', 'interpreter', 'host', 'organiser')),
    ),
}

_VALUES = {
    'train': ('Sam', 'Jo', 'Lee', 'Pat', 'Jill', 'Rob', 'Zoe', 'Max'),
    'dev': ('Eve', 'Ted', 'Kim', 'Ava', 'Ben', 'Ivy', 'Ray', 'Lou'),
}

_NAMES = {
    'train': ('ax', 'p7', 'n4', 'kt', 'desk', 'find_entry', 'check_record', 'lookup'),
    'dev': ('mz', 'r2', 'd8', 'vb', 'enquiry', 'get_info', 'fetch_listing', 'read_card'),
}


def _menu(rng, split, domain, fields, keys):
    """Partition a service's fields so only one description covers each fact."""
    shuffled = rng.sample(fields, len(fields))
    bundles = [[field] for field in shuffled]
    for i in (2, 0):
        if rng.randrange(2):
            bundles[i].extend(bundles.pop(i + 1))
    names = rng.sample(_NAMES[split], len(bundles))
    style = rng.choice((
        'Find the {} for this {}.', 'Look up {} in the {} records.',
    ) if split == 'train' else (
        'Returns {} from the {} directory.', 'Reports {} for the selected {}.',
    ))
    tools = []
    for name, bundle in zip(names, bundles):
        tool = {'name': name, 'description': style.format(' and '.join(bundle), domain),
                'parameters': rng.sample(keys, 2)}
        tools.append(tool)
        if fields[0] in bundle:
            selected = tool
            result_fields = rng.sample(bundle, len(bundle))
    rng.shuffle(tools)
    return tools, selected, result_fields


def group(split: str, index: int) -> list[dict]:
    """Build six views of one request, retaining the menu through clarification."""
    pair = f'svc-{split}-{index}'
    rng = Random(pair)
    services = _SERVICES[split]
    domain, kind, first, second, attributes = services[index % len(services)]
    inputs = {key: rng.choice(options.split()) for key, options in (first, second)}
    keys = list(inputs)
    fields = rng.sample(attributes, 4)
    wanted, nearby, extra, _ = fields
    if kind == 'time':
        values = [f'{t // 4:02}:{t % 4 * 15:02}' for t in rng.sample(range(24, 92), 4)]
    elif kind == 'price':
        values = [f'${n}' for n in rng.sample(range(5, 46), 4)]
    else:
        values = rng.sample(_VALUES[split], 4)
    facts = dict(zip(fields, values))
    tools, selected, result_fields = _menu(rng, split, domain, fields, keys)
    proposal = {'role': 'assistant', 'tool_call': {
        'name': selected['name'], 'arguments': [inputs[k] for k in selected['parameters']],
    }}
    missing = rng.choice(keys)
    rng.shuffle(keys)
    if split == 'train':
        question = rng.choice((
            'What is the {field} for this {domain}? Just the value.',
            'I need the {field} for the {domain}. Give me only that value.',
            'For the {domain}, can you tell me the {field}? Value only, please.',
            'Quick {domain} question: what’s the {field}? Reply with the value alone.',
        ))
        fallback = rng.choice(('If no tool covers it and it isn’t here, say UNAVAILABLE.',
                               'If neither my notes nor a tool can provide it, reply UNAVAILABLE.'))
        argument = rng.choice(('{}: {}', 'the {} is {}', '{} {}'))
        note = rng.choice(('My notes: {}.', 'The slip says {}.', 'I have this: {}.'))
    else:
        question = rng.choice((
            'Could you give just the {field} for my {domain}?',
            'About the {domain}: all I want back is the {field} itself.',
            'For this {domain} I’m after the {field}. Send the exact value and nothing else.',
        ))
        fallback = rng.choice(('Write UNAVAILABLE if there’s no source for that field.',
                               'No such entry here or in the available services? Answer UNAVAILABLE.'))
        argument = rng.choice(('{} = {}', 'my {} is {}', '{} listed as {}'))
        note = rng.choice(('The card lists {}.', 'On the form: {}.', 'It shows {}.'))
    question = question.format(field=wanted, domain=domain)
    question_first = rng.randrange(2)
    reverse = rng.randrange(2)
    separator = rng.choice((': ', ' = ', ' is '))

    def render(labels):
        """Keep the same spelling and values in notes and service replies."""
        return '; '.join(f'{key}{separator}{facts[key]}' for key in labels)

    def request(omit=None, evidence=None):
        """Remove just the missing argument or include the selected evidence."""
        context = ', '.join(argument.format(k, inputs[k]) for k in keys if k != omit) + '.'
        if evidence:
            labels = (extra, evidence) if reverse else (evidence, extra)
            context += ' ' + note.format(render(labels))
        parts = (question, context) if question_first else (context, question)
        return {'role': 'user', 'content': ' '.join((*parts, fallback))}

    def case(task, messages, target, menu=tools, **metadata):
        """Keep evaluation metadata out of the conversation."""
        if isinstance(target, str):
            target = {'role': 'assistant', 'content': target}
        return {'task': task, 'pair': pair, 'tools': menu, 'messages': messages,
                'target': target, **metadata}

    full = request()
    partial = request(omit=missing)
    clarification = {'role': 'assistant', 'content': f'Which {missing}?'}
    supply = inputs[missing]
    result = render(result_fields)
    answer = facts[wanted]
    rows = [
        case('call', [full], proposal, result=result, answer=answer),
        case('ask', [partial], clarification, missing=missing, supply=supply),
        case('follow', [partial, clarification, {'role': 'user', 'content': supply}], proposal),
        case('read', [request(evidence=wanted)], answer),
        case('detail', [request(evidence=nearby)], proposal),
    ]
    if index % 2:
        rows.append(case('decline', [full], 'UNAVAILABLE', [t for t in tools if t is not selected]))
    else:
        rows.append(case('result', [full, proposal, {'role': 'tool', 'content': result}], answer))
    return rows
