"""Offline everyday lookups. Use group('train', i) or group('dev', i) for six matched turns."""

from random import Random

# Each phrase identifies its argument even when the other phrases are omitted.
# A shorter directory can report a standard listing without all the qualifiers.
_SETTINGS = {
    'train': (
        ('bakery', 'shelf price|delivery price|wholesale price|sale price',
         ('product', 'for the {}', 'bagel croissant muffin baguette brownie'),
         ('size', 'in {}', 'small medium large jumbo'),
         ('branch', 'at {}', 'Hilltop Westgate Riverside Midtown')),
        ('campground', 'tent fee|parking fee|firewood fee|shower fee',
         ('site', 'at {}', 'Pines Meadow Bluff Lakeside Quarry'),
         ('season', 'during {}', 'spring summer autumn winter'),
         ('zone', 'in the {} section', 'north south east west')),
        ('garden centre', 'pot price|bouquet price|plant price|basket price',
         ('flower', 'for {}', 'roses lilies tulips dahlias irises'),
         ('colour', 'in {}', 'pink white red yellow'),
         ('store', 'at {}', 'Bloom Bud Sprout Roots')),
        ('print shop', 'copy cost|scan cost|binding cost|lamination cost',
         ('paper', 'on {} paper', 'A3 A4 A5 B5'),
         ('finish', 'with a {} finish', 'glossy matte satin textured'),
         ('shop', 'at {}', 'Ink Press Paper Dot')),
        ('bus service', 'first departure|last departure|first arrival|last arrival',
         ('route', 'on the {} line', 'Copper Bronze Silver Gold Indigo'),
         ('stop', 'at {}', 'Harbour Mill College Pier'),
         ('day', 'on {}', 'Monday Wednesday Friday Sunday')),
        ('food hall', 'breakfast time|lunch time|dinner time|closing time',
         ('stall', 'at {}', 'Toast Basil Pepper Olive Ginger'),
         ('market', 'inside {} Market', 'King Bell Union Castle'),
         ('day', 'on {}', 'Tuesday Thursday Saturday Sunday')),
        ('theatre', 'doors open time|curtain time|interval time|finish time',
         ('show', 'for the play {}', 'Mist Voyage Tide Beacon Rush'),
         ('venue', 'at the {}', 'Palace Regent Empire Lyric'),
         ('date', 'on {}', 'June-4 July-7 May-2 March-8')),
        ('skating rink', 'practice time|lesson time|race time|warmup time',
         ('rink', 'at {}', 'Glacier Polar Frost Snow Iceberg'),
         ('level', 'for {} skaters', 'novice intermediate advanced expert'),
         ('day', 'on {}', 'Monday Tuesday Friday Saturday')),
        ('hotel', 'single rooms|double rooms|family rooms|accessible rooms',
         ('hotel', 'at the {}', 'Dunes Sunset Lagoon Oasis Palm'),
         ('wing', 'in the {} wing', 'garden sea park river'),
         ('floor', 'on the {} floor', 'first second third fourth')),
        ('library', 'reading desks|computers|printers|study rooms',
         ('library', 'at {} Library', 'Orchard Brook Central Civic Bay'),
         ('section', 'in {}', 'fiction history science art'),
         ('floor', 'on the {} floor', 'ground first second third')),
        ('car park', 'free spaces|reserved spaces|disabled spaces|charging points',
         ('garage', 'at {} Garage', 'Bridge Canal Port Station Tower'),
         ('deck', 'on deck {}', 'D1 D2 D3 D4'),
         ('block', 'in block {}', 'A B C E')),
        ('sports centre', 'lockers|benches|showers|changing rooms',
         ('centre', 'at {}', 'Peak Sprint Motion Active Summit'),
         ('building', 'in the {} building', 'main rear new old'),
         ('area', 'near the {}', 'pool gym court track')),
    ),
    'dev': (
        ('boat rental', 'weekend rate|weekday rate|holiday rate|evening rate',
         ('craft', 'for a {}', 'canoe kayak dinghy yacht raft'),
         ('marina', 'out of {}', 'Coral Anchor Reef Gull'),
         ('duration', 'for {} hours', '2 4 6 8')),
        ('radio schedule', 'news slot|weather slot|music slot|sports slot',
         ('channel', 'tuned to {}', 'Pulse Jazz Wave Beat Signal'),
         ('region', 'around {}', 'Kent Essex Devon Dorset'),
         ('month', 'in {}', 'April August October December')),
        ('wildlife reserve', 'nest count|egg count|chick count|adult count',
         ('species', 'for {}', 'owls eagles cranes swans hawks'),
         ('reserve', 'within {} Reserve', 'Marsh Fen Heath Moor'),
         ('year', 'in {}', '2019 2020 2021 2022')),
    ),
}

_NAMES = {
    'train': 'lookup directory report search records desk catalog guide listing inspect',
    'dev': 'fetch consult bulletin digest retrieve index read survey browse register',
}


def _values(rng, split, kind):
    """Sample four distinct prices, clock times or counts from split-specific ranges."""
    dev = split == 'dev'
    if kind == 0:
        return [f'${n}' for n in rng.sample(range(51, 96) if dev else range(3, 49), 4)]
    if kind == 1:
        minutes = (10, 20, 40, 50) if dev else (0, 15, 30, 45)
        return [f'{t // 4:02}:{minutes[t % 4]:02}' for t in rng.sample(range(24, 92), 4)]
    return list(map(str, rng.sample(range(71, 130) if dev else range(5, 65), 4)))


def group(split: str, index: int) -> list[dict]:
    """Vary evidence, required inputs and service availability around one lookup."""
    pair = f'svc-{split}-{index}'
    rng = Random(pair)
    settings = _SETTINGS[split]
    slot = index % len(settings)
    domain, labels, *slots = settings[slot]
    wanted, nearby, extra, other = rng.sample(labels.split('|'), 4)
    facts = dict(zip((wanted, nearby, extra, other), _values(rng, split, slot * 3 // len(settings))))
    count = rng.randint(1, 3)
    fields = [slots[0], *rng.sample(slots[1:], count - 1)]
    inputs = {key: rng.choice(options.split()) for key, _, options in fields}
    keys = list(inputs)
    missing = rng.choice(keys)
    names = iter(rng.sample(_NAMES[split].split(), 5))
    style = rng.choice(('Find {} for the {}.', '{}: {} records.', 'Check {} at the {}.')
                       if split == 'train' else ('Report {} from the {}.', 'Read {} in the {} guide.'))

    def tool(subject, attributes, parameters):
        """Assign an independent alias and positional signature to a listing."""
        return {'name': next(names), 'description': style.format(' and '.join(attributes), subject),
                'parameters': rng.sample(parameters, len(parameters))}

    def unrelated():
        """Draw a different service, including its own required fields."""
        subject, attrs, *args = rng.choice([s for s in settings if s[0] != domain])
        return tool(subject, rng.sample(attrs.split('|'), rng.randint(1, 2)),
                    [arg[0] for arg in rng.sample(args, rng.randint(1, 3))])

    result_fields = [wanted]
    if rng.randrange(2):
        result_fields.append(extra)
    rng.shuffle(result_fields)
    selected = tool(domain, result_fields, keys)
    nearby_keys = keys if rng.randrange(2) else rng.sample([s[0] for s in slots], rng.randint(1, 3))
    tools = [selected, tool(domain, [nearby], nearby_keys)]
    if rng.randrange(2):
        tools.append(tool(domain, [other], rng.sample([s[0] for s in slots], rng.randint(1, 3))))
    if rng.randrange(2):
        tools.append(unrelated())
    rng.shuffle(tools)

    def call(service):
        """Copy values in schema order, independently of their order in the question."""
        return {'role': 'assistant', 'tool_call': {'name': service['name'],
                'arguments': [inputs[k] for k in service['parameters']]}}

    if split == 'train':
        query = rng.choice(('What is the {field} for this {domain}?',
                            'I need the {domain} figure for {field}.',
                            'For the {domain}, could you tell me the {field}?',
                            'Quick question about the {domain}: what’s the {field}?',
                            'Please find the {field} for the {domain}.'))
        contract = rng.choice(('Value only.', 'Just the value, please.', 'Give only the answer.'))
        fallback = rng.choice(('If no source covers it, say UNAVAILABLE.',
                               'Reply UNAVAILABLE if neither my notes nor a service offers it.'))
        note = rng.choice(('The sign says {}.', 'I have this note: {}.', 'The listing shows {}.'))
    else:
        query = rng.choice(('About the {domain}: can I get the {field}?',
                            'For this {domain} I’m after the {field}.',
                            'Could you check the {domain} and give me the {field}?'))
        contract = rng.choice(('Return the value alone.', 'Nothing but the value.'))
        fallback = 'Write UNAVAILABLE if there is no source for that information.'
        note = rng.choice(('From the bulletin: {}.', 'My copy reads {}.'))
    query = query.format(field=wanted, domain=domain)
    if rng.randrange(2):
        contract += ' ' + fallback
    rng.shuffle(fields)
    labeled = rng.randrange(2)
    label = rng.choice(('{}: {}', '{} = {}', 'the {} is {}'))
    phrases = {k: label.format(k, inputs[k]) if labeled else phrase.format(inputs[k])
               for k, phrase, _ in fields}
    question_first = rng.randrange(2)
    separator = rng.choice((': ', ' = ', ' is '))
    position = rng.randrange(2)
    include_extra = rng.randrange(2)

    def render(attributes):
        """Render fields identically for the two kinds of evidence."""
        return '; '.join(f'{attr}{separator}{facts[attr]}' for attr in attributes)

    def request(partial=False, evidence=None):
        """Omit just one phrase or attach a relevant or irrelevant note."""
        context = ', '.join(p for k, p in phrases.items() if not partial or k != missing)
        parts = [query]
        if context:
            parts.insert(int(question_first), context[0].upper() + context[1:] + '.')
        if evidence:
            attributes = [extra] if include_extra else []
            attributes.insert(position, evidence)
            parts.append(note.format(render(attributes)))
        parts.append(contract)
        return {'role': 'user', 'content': ' '.join(parts)}

    def case(task, messages, target, menu=tools, **metadata):
        """Keep supervision and continuation metadata outside the input history."""
        if isinstance(target, str):
            target = {'role': 'assistant', 'content': target}
        return dict(task=task, pair=pair, tools=menu, messages=messages, target=target, **metadata)

    full = request()
    partial = request(partial=True)
    proposal = call(selected)
    clarification = {'role': 'assistant', 'content': f'Which {missing}?'}
    supply = rng.choice(('{}', '{} please', 'Use {}.')).format(inputs[missing])
    follow = [partial, clarification, {'role': 'user', 'content': supply}]
    result = render(result_fields)
    answer = facts[wanted]
    rows = [
        case('call', [full], proposal, result=result, answer=answer),
        case('ask', [partial], clarification, missing=missing, supply=supply),
        case('known', [request(evidence=wanted)], answer),
        case('detail', [request(evidence=nearby)], proposal),
    ]
    variants = ['follow', 'result', 'unavailable']
    if count > 1 and missing != slots[0][0]:
        variants.append('narrow')
    for task in rng.sample(variants, 2):
        if task == 'follow':
            rows.append(case(task, follow, proposal))
        elif task == 'result':
            history = follow if rng.randrange(2) else [full]
            rows.append(case(task, [*history, proposal, {'role': 'tool', 'content': result}], answer))
        else:
            menu = tools.copy()
            if task == 'narrow':
                params = [k for k in selected['parameters'] if k != missing]
                reduced = dict(selected, parameters=params)
                menu[tools.index(selected)] = reduced
                rows.append(case(task, [partial], call(reduced), menu))
            else:
                menu[tools.index(selected)] = unrelated()
                prompt = full
                if fallback not in contract:
                    prompt = dict(full, content=full['content'] + ' ' + fallback)
                rows.append(case(task, [prompt], 'UNAVAILABLE', menu))
    return rows
