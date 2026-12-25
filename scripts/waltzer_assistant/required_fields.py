"""Teach missing-field questions without making 'short prompt' a synonym for 'clarify'."""

from random import Random

# Each quantity can be read for a single grouping or a more specific intersection.
_SCENES = (
    ('route', 'month', ('passenger total', 'delay count', 'number of departures')),
    ('line', 'station', ('arrivals', 'ticket sales', 'number of departures')),
    ('park', 'trail', ('visitor total', 'number of gates', 'maintenance cost')),
    ('contest', 'round', ('high score', 'entry count', 'number of winners')),
    ('tournament', 'team', ('points total', 'number of draws', 'number of wins')),
    ('office', 'department', ('staff total', 'visitor count', 'annual spending')),
    ('branch', 'category', ('sale count', 'items in stock', 'outstanding orders')),
    ('event', 'section', ('admission count', 'remaining seats', 'reservation total')),
    ('depot', 'batch', ('delivery count', 'package weight', 'number of crates')),
    ('club', 'year', ('active members', 'number of meetings', 'membership income')),
    ('county', 'town', ('total population', 'number of schools', 'bus stop count')),
    ('course', 'class', ('average mark', 'student total', 'number of assignments')),
    ('festival', 'stage', ('performer total', 'number of acts', 'audience size')),
    ('marina', 'dock', ('boat total', 'empty berths', 'dock fees')),
    ('factory', 'shift', ('units produced', 'units rejected', 'output value')),
    ('shop', 'brand', ('return count', 'sales total', 'number of products')),
    ('fair', 'stall', ('number of vendors', 'customer count', 'sales total')),
    ('studio', 'series', ('number of episodes', 'episode budget', 'total viewers')),
)
_NAMES = ('Cove', 'Gale', 'Heather', 'Flint', 'Silk', 'Prairie', 'Snow', 'North', 'South', 'Summer',
          'Atlas', 'Amber', 'Pacific', 'Blue', 'Rain', 'Noble', 'Cloud', 'Moss', 'Tower', 'Regal')
_SUFFIXES = ('Point', 'Heights', 'West', 'East', 'Run', 'Place', 'Dale', 'View', 'Falls', 'Way')


def _value(rng, key):
    """Mix proper names, plain numbers and compact codes for ordinary lookup keys."""
    if key == 'month':
        return rng.choice(('May', 'August', 'June', 'March', 'November', 'September'))
    if key == 'year':
        return str(rng.randint(1990, 2025))
    if key in ('shift', 'round', 'section', 'dock', 'stall', 'class', 'batch') or not rng.randrange(5):
        return rng.choice(('{}{}', '{}-{}', '{1}')).format(rng.choice('CFMDEBRW'), rng.randint(1, 99))
    return rng.choice(_NAMES) + ' ' + rng.choice(_SUFFIXES)


def group(index):
    """Keep wording fixed while changing mandatory fields, then supply the missing detail in a follow-up."""
    rng = Random(f'fields:{index}')
    a, b, metrics = rng.choice(_SCENES)
    values = {a: _value(rng, a), b: _value(rng, b)}
    while values[a] == values[b]:
        values[b] = _value(rng, b)
    aliases = rng.sample(('sand', 'quill', 'bay', 'hazel', 'kite', 'spruce', 'ink', 'aqua'), 3)
    names = {m: rng.choice((alias, 'read_' + m.replace(' ', '_'), 'lookup_' + alias))
             for m, alias in zip(metrics, aliases, strict=True)}
    target = rng.choice(metrics)
    order = rng.sample(metrics, rng.randint(2, 3))
    if target not in order:
        order[rng.randrange(len(order))] = target
    inputs = {m: rng.sample([a, b], 2) for m in order}
    shape = rng.choice(('Return the {metric} by {keys}.', 'Look up {metric}. Required: {keys}.',
                        'Get the {metric} for the given {keys}.'))

    def menu(single=None):
        """Give all choices the same arity so that the selected name is not leaked."""
        tools = []
        for m in order:
            keys = [single] if single else inputs[m]
            desc = shape.format(metric=m, keys=' and '.join(keys))
            tools.append({'name': names[m], 'parameters': keys, 'description': desc})
        return tools

    template = rng.choice(("What's the {metric} for {data}?", 'For {data}, could you check the {metric}?',
                           'I need the {metric}. Details: {data}.', 'Check the {metric} for {data}, please.',
                           'Look up {metric}. I have {data}.'))
    render = rng.choice(('{} {}', '{}: {}', '{} = {}', '{} {}'))
    join = rng.choice((', ', ' and ', ' / '))
    facts = {k: render.format(k, v) for k, v in values.items()}
    only, other = rng.sample([a, b], 2)
    cases = []

    def request(*keys):
        """Keep the same syntax on both partial and complete records."""
        return {'role': 'user', 'content': template.format(metric=target, data=join.join(facts[k] for k in keys))}

    def record(kind, tools, messages):
        """Store ordinary dialogues with the local exercise identifier only in metadata."""
        cases.append({'tools': tools, 'messages': messages,
                      'execution': {'schema_id': f'fields_{a}_{b}', 'task_id': kind}})

    def result(keys, answer):
        """Follow the order defined by the declaration, not the request."""
        call = {'name': names[target], 'arguments': [values[key] for key in keys]}
        response = rng.choice((f'{target.capitalize()}: {answer}.', f'{answer}.', f'I found {answer}.'))
        return [{'role': 'assistant', 'tool_call': call}, {'role': 'tool', 'content': f'{target}: {answer}'},
                {'role': 'assistant', 'content': response}]

    details = menu()
    answer = rng.randint(2, 79)
    lookup = result(inputs[target], answer)
    record('complete', details, [request(only, other), *lookup])
    for present, absent in ((only, other), (other, only)):
        user = request(present)
        question = rng.choice(('Which {}?', 'What {} should I check?', 'Which {} do you mean?')).format(absent)
        ask = {'role': 'assistant', 'content': question}
        record('missing', details, [user, ask])
        record('sufficient', menu(present), [user, *result([present], rng.randint(answer, 99))])
        if present == only:
            followup = rng.choice(('{}', '{} please.', 'I meant {}.')).format(values[absent])
            record('resolved', details, [user, ask, {'role': 'user', 'content': followup}, *lookup])
    rng.shuffle(cases)
    return cases
