"""Matched arithmetic, comparison and handoff lessons for the local assistant trial."""

import random

_NAMES = {
    'train': (
        'Amy', 'Ben', 'Cal', 'Dana', 'Eli', 'Fay', 'Gus', 'Hope', 'Ivy', 'Jack',
        'Kim', 'Leo', 'Mia', 'Noah', 'Omar', 'Pia', 'Rose', 'Sam', 'Tom', 'Zoe',
    ),
    'dev': (
        'Ada', 'Bill', 'Cora', 'Dean', 'Eve', 'Finn', 'Grace', 'Hugo', 'Ian', 'June',
        'Kai', 'Lily', 'Max', 'Nina', 'Otto', 'Paul', 'Ruth', 'Seth', 'Tina', 'Will',
    ),
}
_ITEMS = {
    'train': ('pen', 'stamp', 'sticker', 'card', 'magnet', 'pencil', 'bookmark', 'badge'),
    'dev': ('plum', 'lime', 'apple', 'pear', 'peach', 'lemon', 'melon', 'fig'),
}
_TOOLS = {
    'train': (
        ('city day', 'Find the weather forecast.'), ('team date', 'Check a match score.'),
        ('title author', 'Look up a book.'), ('station line', 'Show train departures.'),
    ),
    'dev': (
        ('airport date', 'Show flight delays.'), ('band city', 'Find concerts.'),
        ('town day', 'Check local tide times.'), ('artist album', 'List songs.'),
    ),
}


def _menu(rng, split):
    """Offer unrelated services on half the pairs, never a way to solve the problem."""
    if rng.randrange(2):
        return []
    tools = []
    for handle, (fields, description) in zip(
        rng.sample(range(100), 2), rng.sample(_TOOLS[split], rng.randint(1, 2))
    ):
        parameters = fields.split()
        rng.shuffle(parameters)
        tools.append({'name': f't{handle}', 'parameters': parameters, 'description': description})
    return tools


def _math(rng, split):
    """Reverse the direction of an inventory change without moving the distractor."""
    owner, other = rng.sample(_NAMES[split], 2)
    item = rng.choice(_ITEMS[split])
    plural = 'peaches' if item == 'peach' else item + 's'
    start = rng.randint(5, 12)
    # A difference equal to the second operand would put the answer in the plan.
    change = rng.choice([n for n in range(2, start) if start != 2 * n])
    extra = rng.randint(2, 12)
    if split == 'train':
        verb = rng.choice(('starts with', 'has'))
        gain, loss = rng.choice((('gets', 'gives away'), ('buys', 'sells')))
        question = rng.choice((f'How many {plural} does {owner} have now?',
                               f'How many {plural} does {owner} end up with?'))
        format_hint = rng.choice(('Digits only.', 'Just the number.'))
        operations = ('add', 'subtract')
    else:
        verb = rng.choice(('brings', 'packs'))
        gain, loss = rng.choice((('receives', 'donates'), ('picks up', 'drops off')))
        question = rng.choice((f'How many {plural} are with {owner} at the end?',
                               f'What is the new count of {plural} for {owner}?'))
        format_hint = rng.choice(('Reply with one number.', 'Give the count in digits.'))
        operations = ('plus', 'minus')
    facts = [f'{owner} {verb} {start} {plural}.', f'{other} {verb} {extra} {plural}.']
    rng.shuffle(facts)
    opening = ' '.join(facts)
    for action, operation, answer in ((gain, operations[0], start + change),
                                      (loss, operations[1], start - change)):
        prompt = f'{opening} Then {owner} {action} {change} {plural}. {question} {format_hint}'
        yield [prompt], str(answer), f'{operation} {start} {change}'


def _rule(rng, split):
    """Move one measurement across a limit, including occasional exact fits."""
    name, other = rng.sample(_NAMES[split], 2)
    low, limit, high = sorted(rng.sample(range(2, 21), 3))
    minimum = rng.choice((True, False))
    if rng.randrange(3) == 0:
        if minimum:
            high = limit
        else:
            low = limit
    extra = rng.randint(2, 20)
    if split == 'train':
        event = rng.choice(('show', 'tour', 'game', 'play', 'concert', 'fair'))
        if minimum:
            terms = rng.choice((f'A ticket to the {event} costs ${limit}.',
                                f'The {event} charges ${limit} per person.'))
            fact = '{name} has ${value}.'
            question = rng.choice((f'Can {name} afford one ticket?',
                                   f'Does {name} have enough for admission?'))
        else:
            terms = f'Each person can spend up to ${limit} at the {event}.'
            fact = '{name} spent ${value}.'
            question = rng.choice((f'Did {name} stay within budget?',
                                   f'Was {name} at or below the spending limit?'))
        hint = 'Answer YES or NO only.'
        operation = 'check budget'
    else:
        place = rng.choice(('cabin', 'van', 'suite', 'tent', 'boat', 'room'))
        fact = "{name}'s group has {value} people."
        if minimum:
            terms = f'Booking the {place} requires at least {limit} people.'
            question = rng.choice((f"Is {name}'s group large enough to book it?",
                                   f"Does {name}'s group meet the minimum size?"))
        else:
            terms = rng.choice((f'The {place} holds up to {limit} people.',
                                f'The {place} has a limit of {limit} people.'))
            question = rng.choice((f"Will {name}'s group fit in the {place} alone?",
                                   f"Is the {place} big enough for just {name}'s group?"))
        hint = 'Reply only YES or NO.'
        operation = 'check capacity'
    facts = [terms, fact.format(name=other, value=extra), fact]
    rng.shuffle(facts)
    for value in (low, high):
        evidence = ' '.join(facts).format(name=name, value=value)
        fits = value >= limit if minimum else value <= limit
        relation = 'minimum' if minimum else 'maximum'
        plan = f'{operation} {value} {relation} {limit}'
        yield [f'{evidence} {question} {hint}'], 'YES' if fits else 'NO', plan


def _track(rng, split):
    """Resolve an object to its first holder before following a named handoff."""
    first, second, left, right = rng.sample(_NAMES[split], 4)
    if split == 'train':
        items = rng.sample(('key', 'map', 'note', 'ring', 'watch', 'ticket', 'book', 'flag'), 2)
        holds = rng.choice(('{who} has the {item}.', '{who} holds the {item}.'))
        passes = rng.choice(('{who} hands the item to {to}.', '{to} takes the item from {who}.'))
        ack = 'Got it.'
        ask = rng.choice(('Who has the {item} now?', 'Who ends up with the {item}?'))
        hint, operation = 'Name only.', 'track'
    else:
        items = rng.sample(('drill', 'saw', 'hammer', 'brush', 'wrench', 'ladder', 'file', 'rake'), 2)
        holds = rng.choice(('{who} carries the {item}.', 'The {item} is with {who}.'))
        passes = rng.choice(('{who} gives the tool to {to}.', '{to} collects the tool from {who}.'))
        ack = 'Understood.'
        ask = rng.choice(('Who is holding the {item} now?', 'Who received the {item}?'))
        hint, operation = 'Give just the name.', 'follow'
    facts = [holds.format(who=first, item=items[0]), holds.format(who=second, item=items[1])]
    actions = [passes.format(who=first, to=left), passes.format(who=second, to=right)]
    rng.shuffle(facts)
    rng.shuffle(actions)
    for item, source, answer in zip(items, (first, second), (left, right)):
        question = ' '.join((*actions, ask.format(item=item), hint))
        yield [' '.join(facts), ack, question], answer, f'{operation} {item} from {source}'


def group(split: str, index: int) -> list[dict]:
    """Return three adjacent counterfactual pairs with randomized baseline direction."""
    if split not in _NAMES:
        raise ValueError('Expected train or dev')
    rng = random.Random(f'cf_logic:{split}:{index}')
    records = []
    for task, make_pair in (('math', _math), ('rule', _rule), ('track', _track)):
        tools = _menu(rng, split)
        pair = list(make_pair(rng, split))
        rng.shuffle(pair)
        for suffix, (turns, answer, plan) in zip(('', '_flip'), pair, strict=True):
            records.append({
                'task': task + suffix,
                'tools': tools,
                'messages': [{'role': role, 'content': text}
                             for role, text in zip(('user', 'assistant', 'user'), turns)],
                'target': {'role': 'assistant', 'content': answer},
                'plan': plan,
            })
    return records
