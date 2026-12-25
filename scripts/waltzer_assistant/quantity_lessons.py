"""Training pairs for tracking small inventories and computing signed changes."""

import random

_NAMES = (
    'Maya', 'Ben', 'Nora', 'Lee', 'Sam', 'Max', 'Jo', 'Ravi', 'Eva', 'Finn',
    'Ana', 'Grace', 'Leo', 'Kai', 'Zoe', 'Omar', 'Ivy', 'Theo', 'Lily', 'Alex',
)
_ITEMS = (
    'marble', 'sticker', 'coin', 'pencil', 'shell', 'bead', 'stamp', 'card',
    'button', 'crayon', 'token', 'postcard', 'magnet', 'bookmark', 'badge',
)
_QUESTIONS = (
    'How many {item}s does {name} have now?',
    'How many {item}s does {name} end up with?',
    'At the end, how many {item}s does {name} have?',
    'What is the final number of {item}s that {name} has?',
)
_DIGITS = ('Just the number, please.', 'Answer using digits only.', 'Give only the number.')
_EQUATION = ('Show the calculation as one equation.', 'Answer with a single equation.')
_TRANSFERS = (
    '{giver} gives {amount} to {receiver}.',
    '{receiver} gets {amount} from {giver}.',
    '{giver} hands {receiver} {amount} to keep.',
    '{receiver} receives {amount} as a gift from {giver}.',
)


def _count(n: int, item: str) -> str:
    """Render a quantity with a regularly inflected noun."""
    return f'{n} {item}' if n == 1 else f'{n} {item}s'


def _opening(rng, item, *owners):
    """Vary the order of the starting counts independently of the question."""
    verb = rng.choice(('has', 'starts with', 'begins with'))
    facts = [f'{name} {verb} {_count(n, item)}.' for name, n in owners]
    rng.shuffle(facts)
    return ' '.join(facts)


def _expression(initial, changes):
    """Write the signed changes in chronological order."""
    terms = ''.join(f" {'+' if n > 0 else '-'} {abs(n)}" for n in changes)
    return f'{initial}{terms}'


def _record(task, prompt, initial, changes, instruction):
    """Compute the answer using only the changes to the requested inventory."""
    result = initial + sum(changes)
    answer = str(result)
    if instruction in _EQUATION:
        answer = f'{_expression(initial, changes)} = {result}'
    return {
        'tools': [],
        'messages': [
            {'role': 'user', 'content': f'{prompt} {instruction}'},
            {'role': 'assistant', 'content': answer},
        ],
        'execution': {'schema_id': 'quantity', 'task_id': task},
    }


def _transfer(rng, limit, instruction):
    """Ask about both sides of the same gift, avoiding equal ending counts."""
    giver, receiver, friend = rng.sample(_NAMES, 3)
    item, other = rng.sample(_ITEMS, 2)
    sent = rng.randint(1, 7)
    before = rng.randint(sent, limit)
    held = rng.choice([n for n in range(limit - sent + 1) if n + sent != before - sent])
    opening = _opening(rng, item, (giver, before), (receiver, held))
    gift = rng.choice(_TRANSFERS).format(giver=giver, receiver=receiver, amount=_count(sent, item))
    facts = [opening, gift]
    if rng.randrange(3):
        extra = _count(rng.randint(1, 9), other)
        facts.insert(rng.randrange(1, 3), rng.choice((
            f'{friend} buys {extra}.', f'{giver} also has {extra}.',
            f'{receiver} finds {extra}.',
        )))
    question = rng.choice(_QUESTIONS)
    story = ' '.join(facts)
    return [
        _record('transfer', f'{story} {question.format(item=item, name=name)}', start, (delta,), instruction)
        for name, start, delta in ((giver, before, -sent), (receiver, held, sent))
    ]


def _redirect(rng, limit):
    """Change who receives or gives the gift while keeping the question fixed."""
    focus, alternate, third = rng.sample(_NAMES, 3)
    item = rng.choice(_ITEMS)
    amount = rng.randint(1, 6)
    receiving = rng.choice((True, False))
    low, high = (0, limit - amount) if receiving else (amount, limit)
    initial = rng.randint(low, high)
    opening = _opening(rng, item, (focus, initial), (alternate, rng.randint(low, high)),
                       (third, rng.randint(limit - high, limit - low)))
    template = rng.choice(_TRANSFERS)
    question = rng.choice(_QUESTIONS).format(item=item, name=focus)
    instruction = rng.choice(_DIGITS)
    pair = []
    for participant in (focus, alternate):
        giver, receiver = (third, participant) if receiving else (participant, third)
        gift = template.format(giver=giver, receiver=receiver, amount=_count(amount, item))
        changes = (amount if receiving else -amount,) if participant == focus else ()
        pair.append(_record('redirect', f'{opening} {gift} {question}', initial, changes, instruction))
    return pair


def _steps(rng, limit, instruction):
    """Contrast two possible last steps in a story or its symbolic equivalent."""
    name, friend = rng.sample(_NAMES, 2)
    item = rng.choice(_ITEMS)
    first = rng.choice((-1, 1)) * rng.randint(1, 6)
    middle = rng.randint(max(1, first), min(limit - 1, limit + first))
    initial = middle - first
    choices = [n for n in range(-min(6, middle), min(6, limit - middle) + 1) if n]
    last_steps = rng.sample(choices, 2)
    symbolic = rng.randrange(4) == 0
    question = rng.choice(_QUESTIONS).format(name=name, item=item)
    opening = _opening(rng, item, (name, initial))
    gain = rng.choice(('buys', 'finds', 'wins'))
    loss = rng.choice(('loses', 'gives away', 'sells'))
    action = gain if first > 0 else loss
    story = f'{opening} {name} {action} {_count(abs(first), item)}.'
    if rng.choice((True, False)):
        story += f' {friend} buys {_count(rng.randint(1, 8), item)}.'
    pair = []
    for last in last_steps:
        if symbolic:
            prompt = f'What is {_expression(initial, (first, last))}?'
            task = 'calculation'
        else:
            action = gain if last > 0 else loss
            prompt = f'{story} Then {name} {action} {_count(abs(last), item)}. {question}'
            task = 'two_steps'
        pair.append(_record(task, prompt, initial, (first, last), instruction))
    return pair


def group(index: int) -> list[dict]:
    """Build three matched pairs with shuffled presentation and answer styles."""
    rng = random.Random(f'quantity:{index}')
    limit = rng.choice((16, 18, 20, 20, 55))
    direct, equation = rng.choice(_DIGITS), rng.choice(_EQUATION)
    styles = rng.sample((direct, equation), 2)
    rows = _transfer(rng, limit, styles[0])
    rows.extend(_redirect(rng, limit))
    rows.extend(_steps(rng, limit, styles[1]))
    rng.shuffle(rows)
    return rows
