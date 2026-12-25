"""Everyday read-only assistance: ask, call, or use a fact supplied in the request.

Each pair has the same tool declarations, assistant targets and observations. In the
second version the user replies to a clarification without repeating the whole request.
"""

from random import Random

from availability_lessons import _MONTHS, _PLACES, _TIMES

# (property, alternative wording, possible offline observations). Never contact a service.
_CONDITIONS = ('overcast', 'sunny', 'windy', 'rainy', 'foggy', 'snowy', 'clear', 'partly cloudy')
_COUNTS = tuple(map(str, range(2, 83)))
_FEES = tuple(f'£{n}' for n in range(2, 49))
_LOCATIONS = (*_PLACES, 'Derby', 'Swansea', 'Dover', 'Lancaster', 'Plymouth', 'Truro', 'Reading', 'Inverness')
_VENUES = ('Beacon', 'Olive', 'Lakeside', 'Eastgate', 'Meadow', 'Abbey', 'Oak', 'Starlight', 'Lion', 'Beech')
_CLASSES = ('drawing', 'pottery', 'fencing', 'dancing', 'piano', 'French', 'sculpture', 'robotics')
_LINES = tuple(f'{a}{i}' for i in range(2, 56) for a in ('T', 'N', 'B', 'A', 'L'))
_DOMAINS = (
    ('city', 'in', _LOCATIONS, (
        ('weather', 'weather forecast', _CONDITIONS), ('local time', 'time', _TIMES),
        ('temperature', 'air temperature', tuple(f'{k} C' for k in range(3, 32))),
        ('sunset time', 'time of sunset', _TIMES))),
    ('museum', 'at', tuple(f'{v} Museum' for v in _VENUES), (
        ('last admission time', 'last entry time', _TIMES), ('entry fee', 'admission price', _FEES),
        ('visitor count', 'number of visitors', _COUNTS))),
    ('class', 'for', _CLASSES, (
        ('lesson fee', 'class price', _FEES), ('class size', 'number of students', _COUNTS),
        ('start time', 'lesson time', _TIMES))),
    ('route', 'on', _LINES, (
        ('travel time', 'trip duration', tuple(f'{k} minutes' for k in range(9, 120))),
        ('single fare', 'ticket price', _FEES), ('last departure', 'last departure time', _TIMES))),
    ('cinema', 'at', tuple(f'{v} Cinema' for v in _VENUES), (
        ('last screening', 'final show time', _TIMES), ('adult ticket price', 'adult ticket cost', _FEES),
        ('number of showings', 'screening count', _COUNTS))),
    ('hotel', 'at', tuple(f'{v} Hotel' for v in _VENUES), (
        ('room rate', 'room price', _FEES), ('room availability', 'number of free rooms', _COUNTS),
        ('parking charge', 'car park fee', _FEES))),
    ('park', 'at', tuple(f'{v} Park' for v in _VENUES), (
        ('gate closing time', 'park closing time', _TIMES), ('cycle hire fee', 'bike rental price', _FEES),
        ('parking capacity', 'number of parking spots', _COUNTS))),
)


def _catalog(rng, intents):
    """Vary name, order and date requirements independently for each function."""
    aliases = rng.sample(('birch', 'apex', 'glow', 'vale', 'canyon', 'bayou', 'lilac', 'lantern'), len(intents))
    result = []
    for (title, alternative, _), alias in zip(intents, aliases, strict=True):
        name = rng.choice((alias, 'get_' + title.replace(' ', '_'), 'check_' + alternative.replace(' ', '_')))
        dated = title != 'local time' and rng.choice((False, True))
        result.append((title, name, rng.choice((title, alternative)), dated))
    rng.shuffle(result)
    return result


def group(index):
    """Build matched episodes. Only turn three of the resolved conversation differs."""
    rng = Random(f'conversation:{index}')
    field, prep, candidates, operations = rng.choice(_DOMAINS)
    entity, other = rng.sample(candidates, 2)
    date = f'{rng.randint(1, 28)} {rng.choice(_MONTHS)}'
    title, alt, choices = rng.choice(operations)
    value, unrelated = rng.sample(choices, 2)
    metric = rng.choice((title, alt))
    inputs = {field: entity, 'date': date}
    catalog = _catalog(rng, operations)
    date_first = rng.choice((True, False))
    active = next(name for key, name, _, _ in catalog if key == title)

    def declare(dated):
        """Only the target changes between two otherwise identical menus."""
        offered = []
        for key, name, label, default in catalog:
            needs_date = dated if key == title else default
            params = [field, 'date'] if needs_date else [field]
            if date_first:
                params.reverse()
            desc = f'Look up the {label} by {field}' + (' and date.' if needs_date else ' for today.')
            offered.append({'name': name, 'parameters': params, 'description': desc})
        return offered

    narrow, wide = declare(False), declare(True)
    phrasing = rng.choice(('What is the {metric}{tail}?', 'I need the {metric}{tail}.',
                           'Could you find the {metric}{tail}?', 'Please check the {metric}{tail}.',
                           'Can you tell me the {metric}{tail}?', 'Any idea about the {metric}{tail}?'))

    def request(who, when):
        """Omit absent phrases completely, rather than adding an artificial missing marker."""
        where = f' {prep} {who}' if who else ''
        day = f' on {when}' if when else ''
        return phrasing.format(metric=metric, tail=where + day)

    def user(text):
        """Frame user-supplied data as input only."""
        return {'role': 'user', 'content': text}

    def example(tools, messages):
        """Use the standard conversation envelope without an external execution trace."""
        return {'tools': tools, 'messages': messages}

    def finish(tools, datum, source=inputs):
        """Return a deterministic observation after a correct call, in the declared field order."""
        func = next(t for t in tools if t['name'] == active)
        call = {'name': active, 'arguments': [source[k] for k in func['parameters']]}
        return [{'role': 'assistant', 'tool_call': call}, {'role': 'tool', 'content': datum},
                {'role': 'assistant', 'content': f'The {title} is {datum}.'}]

    # The same incomplete relative-to-date question is sufficient under the one-parameter schema.
    single = request(entity, None)
    full = request(entity, date)
    single_answer = rng.choice([v for v in choices if v not in (value, unrelated)])
    common = [example(narrow, [user(single), *finish(narrow, single_answer)])]
    if title == 'local time':
        # A date alone doesn't define an instant: use two current lookups instead.
        common.append(example(narrow, [user(request(other, None)), *finish(narrow, unrelated, {field: other})]))
    else:
        common.append(example(wide, [user(full), *finish(wide, value)]))

    # An already supplied answer applies only if it describes the requested subject and time.
    evidence = rng.choice(('Today', 'Latest bulletin', 'Posted information', 'Current update'))
    order = rng.choice(('{fact} {request}', '{request} {fact}'))
    for subject, fact in ((entity, single_answer), (other, unrelated)):
        text = f'{evidence}: {title} {prep} {subject} is {fact}.'
        prompt = order.format(fact=text, request=single)
        turn = finish(narrow, single_answer)
        common.append(example(narrow, [user(prompt), *(turn[-1:] if subject == entity else turn)]))

    # A date isn't always required. A bare reply can also fill the only field of a one-argument API.
    variants = [(narrow, field, request(None, None), single, single_answer)]
    if title != 'local time':
        variants.extend(((wide, 'date', single, full, value), (wide, field, request(None, date), full, value)))
    tools, missing, partial, repeated, result = rng.choice(variants)
    question = rng.choice(('Which {}?', 'What {} should I use?', 'Which {} do you mean?')).format(missing)
    opening = [user(partial), {'role': 'assistant', 'content': question}]
    common.append(example(tools, opening))
    brief = rng.choice(('{}', '{}, please.', 'I meant {}.', 'It is {}.')).format(inputs[missing])
    closing = finish(tools, result)
    return common, example(tools, [*opening, user(repeated), *closing]), example(tools, [*opening, user(brief), *closing])
