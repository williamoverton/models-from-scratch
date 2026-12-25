"""Deterministic short-answer stories and their matched lookup controls."""

from random import Random

_NAMES = (
    ['Anna', 'Ben', 'Carl', 'Dan', 'Ella', 'Finn', 'Grace', 'Henry', 'Jack', 'Kate', 'Lily', 'Max', 'Mia', 'Noah', 'Paul', 'Rose', 'Sam', 'Tom', 'Zoe', 'Alice'],
    ['Ada', 'Blake', 'Clare', 'Dean', 'Eva', 'Fred', 'Gina', 'Hugo', 'Iris', 'Joel', 'Leah', 'Nina', 'Owen', 'Pete', 'Ruth', 'Sean'],
    ['Amy', 'Bill', 'Cody', 'Dora', 'Evan', 'Fran', 'Ian', 'Jane', 'Kyle', 'Lisa', 'Mark', 'Nora', 'Oscar', 'Ray', 'Sara', 'Theo'],
)
_PLACES = (
    ['kitchen', 'hall', 'garden', 'office', 'bedroom', 'park', 'garage', 'cellar', 'library', 'yard', 'shop', 'school'],
    ['attic', 'barn', 'basement', 'beach', 'studio', 'lobby', 'porch', 'station', 'cafe', 'museum'],
    ['market', 'shed', 'bathroom', 'gym', 'balcony', 'orchard', 'bank', 'farm', 'hotel', 'pool'],
)
_ITEMS = (
    ['book', 'ball', 'hat', 'key', 'pen', 'cup', 'bag', 'ring', 'notebook', 'coin', 'brush', 'toy'],
    ['map', 'watch', 'scarf', 'bell', 'ticket', 'bottle', 'mask', 'glove', 'pencil', 'card'],
    ['lamp', 'box', 'doll', 'badge', 'fork', 'camera', 'phone', 'mirror', 'towel', 'basket'],
)
_GOODS = (
    ['apples', 'pears', 'cookies', 'eggs', 'oranges', 'stickers', 'beads', 'marbles', 'buttons', 'cakes', 'socks', 'bananas'],
    ['peaches', 'stamps', 'carrots', 'muffins', 'shells', 'pins', 'plums', 'grapes'],
    ['lemons', 'nuts', 'ribbons', 'rolls', 'berries', 'tiles', 'cherries', 'potatoes'],
)
_TRAITS = (
    ['quiet', 'tall', 'kind', 'young', 'lucky', 'brave', 'polite', 'quick', 'wise', 'calm', 'strong', 'clever', 'patient', 'shy'],
    ['friendly', 'short', 'curious', 'rich', 'gentle', 'happy', 'famous', 'honest', 'careful', 'bold'],
    ['tired', 'proud', 'helpful', 'smart', 'popular', 'funny', 'neat', 'busy', 'hungry', 'confident'],
)


def _tracking(rng, s, side, direct):
    a, b, c, d, e = rng.sample(_NAMES[s], 5)
    x, y, old, other = rng.sample(_PLACES[s], 4)
    item, spare = rng.sample(_ITEMS[s], 2)
    move = rng.choice((('went to', 'walked to', 'moved to'), ('entered', 'headed to'),
                       ('ran to', 'made it to'))[s])
    pass_to = rng.choice((('gave', 'passed', 'handed'), ('sent', 'delivered'),
                          ('brought', 'carried'))[s])
    # Use explicit transfers even when a delivery verb alone would not imply possession.
    transfer = (f'{a} {pass_to} the {item} to {b}.', f'{a} {pass_to} the {item} to {b} to keep.',
                f'{a} {pass_to} the {item} to {b} and handed it over.')[s]
    events = [(f'{a} picked up the {item}.', f'{a} took the {item}.', f'{a} grabbed the {item}.')[s]]
    kind = rng.choice(('holder', 'carried', 'person'))
    if kind == 'holder':
        answer = (c, d)[side]
        events += [transfer, (f'{b} gave the {item} to {answer}.', f'{answer} received the {item} from {b}.',
                              f'{b} let {answer} take the {item}.')[s]]
        lookup = (f'{answer} holds the {item}.', f'The {item} is with {answer}.',
                  f'Current holder of the {item}: {answer}.')[s]
        question = rng.choice(((f'Who has the {item} now?', f'Who is holding the {item}?'),
                               (f'Who ended up with the {item}?', f'Who has the {item} at the end?'),
                               (f'Who holds the {item} now?', f'Who has the {item} last?'))[s])
    else:
        answer = (x, y)[side]
        if kind == 'carried':
            # Both candidates travel regardless of who took the object.
            recipient = (b, c)[side]
            events.append((f'{a} handed the {item} to {recipient}.', f'{recipient} took the {item} from {a}.',
                           f'{a} gave {recipient} the {item} to carry.')[s])
            trips = [f'{b} {move} the {x}.', f'{c} {move} the {y}.']
            rng.shuffle(trips)
            events.extend(trips)
            subject = f'the {item}'
        else:
            events += [transfer, f'{b} {move} the {old}.', f'{b} {move} the {answer}.']
            subject = b
        lookup = (f'Final location of {subject}: {answer}.', f'Last place recorded for {subject}: {answer}.',
                  f'Current location for {subject}: {answer}.')[s]
        question = rng.choice(((f'Where is {subject} now?', f'Where is {subject} at the end?'),
                               (f'Where did {subject} end up?', f'Where is {subject} currently?'),
                               (f'Where can I find {subject} now?', f'Where is {subject} after all that?'))[s])
    if direct:
        events = [events[0], lookup]
    for noise in (f'{e} {move} the {other}.', (f'{e} has the {spare}.', f'{e} holds the {spare}.',
                                             f'{e} is carrying the {spare}.')[s]):
        events.insert(rng.randrange(len(events) + 1), noise)
    instruction = ('Answer in one word.', 'Give only the name or place.', 'One word only.')[s]
    return ' '.join(events + [instruction, question]), answer


# Signed changes of at least two keep every item phrase plural. Work backward
# from two distinct totals, keeping all intermediate inventories nonnegative.
_DELTAS = tuple(range(-6, -1)) + tuple(range(2, 7))


def _arithmetic(rng, s, side, direct):
    name, friend = rng.sample(_NAMES[s], 2)
    goods = rng.choice(_GOODS[s])
    totals = rng.sample(range(16), 2)
    total = totals[side]
    lowest = min(totals)
    changes = []
    for _ in range(rng.randint(1, 2)):
        delta = rng.choice([n for n in _DELTAS if lowest - n >= 2])
        changes.append(delta)
        lowest -= delta
    start = total - sum(changes)
    kind = rng.randrange(3)
    opening = (f'{name} had {start} {goods}.', f'{name} started with {start} {goods}.',
               f'At first {name} owned {start} {goods}.')[s]
    events = [opening]
    for delta in reversed(changes):
        n = abs(delta)
        if delta > 0:
            event = ((f'{name} bought {n} more.', f'{friend} gave {name} {n} more.', f'{name} found {n} more.'),
                     (f'{name} purchased another {n}.', f'{name} received {n} more from {friend}.', f'{name} collected {n} more.'),
                     (f'{name} paid for {n} more to take home.', f'{friend} handed {name} another {n}.', f'{name} picked up another {n}.'))
        else:
            event = ((f'{name} sold {n}.', f'{name} gave {n} to {friend}.', f'{name} lost {n}.'),
                     (f'{name} returned {n} to the shop.', f'{friend} took {n} from {name}.', f'{name} threw away {n}.'),
                     (f'{name} traded in {n} for cash.', f'{name} donated {n} to {friend}.', f'{name} misplaced {n}.'))
        events.append(event[s][kind])
    distractor = rng.randint(2, 18)
    if direct:
        events = [(f'{friend} had {distractor} {goods}.', f'{friend} started with {distractor} {goods}.',
                   f'At first {friend} owned {distractor} {goods}.')[s],
                  (f'Final count for {name}: {total}.', f'The last tally for {name} was {total}.',
                   f"{name}'s closing inventory: {total}.")[s]]
    question = rng.choice(((f'How many {goods} does {name} have now?', f'How many {goods} are left with {name}?'),
                           (f'How many {goods} did {name} finish with?', f'What is the final count of {goods} for {name}?'),
                           (f'How many {goods} remain with {name}?', f'How many {goods} has {name} got in the end?'))[s])
    instruction = ('Give just the number.', 'Answer with digits only.', 'Write only a number.')[s]
    return ' '.join(events + [instruction, question]), str(total)


def _logic(rng, s, side, direct):
    name, other = rng.sample(_NAMES[s], 2)
    first, second, unrelated, target = rng.sample(_TRAITS[s], 4)
    positive, negative = target, f'not {target}'
    if rng.randrange(2):
        positive, negative = negative, positive
    # The first matching premise proves the claim, the second refutes it.
    # A third fact triggers neither. Predicate order and signs are independent.
    premises = [rng.choice(('', 'not ')) + trait for trait in (first, second, unrelated)]
    rules = []
    for premise, result in zip(premises, (positive, negative)):
        rules.append(rng.choice(((f'If someone is {premise}, they are {result}.', f'Anyone who is {premise} is {result}.'),
                                 (f'Everyone who is {premise} is {result}.', f'If a person is {premise}, that person is {result}.'),
                                 (f'People who are {premise} are {result}.', f'Being {premise} implies being {result}.'))[s]))
    choice = rng.sample(range(3), 2)[side]
    answer = ('true', 'false', 'unknown')[choice]
    claim = f'{name} is {positive}'
    noise = rng.choice(premises)
    facts = [f'{other} is {noise}.', f'{name} is {premises[choice]}.']
    if direct:
        facts[1] = (f'Answer key for "{claim}": {answer}.', f'The recorded verdict on "{claim}" is {answer}.',
                    f'Given label for "{claim}": {answer}.')[s]
    context = rules + facts
    rng.shuffle(context)
    question = (f'Using only this information, is "{claim}" true, false or unknown?',
                f'Based only on the text, classify "{claim}" as true, false or unknown.',
                f'What follows from the given details alone? Reply true, false or unknown for "{claim}".')[s]
    return ' '.join(context + [question]), answer


_FAMILIES = {'tracking': _tracking, 'arithmetic': _arithmetic, 'logic': _logic}


def lesson(split: str, family: str, index: int, *, direct: bool = False) -> dict:
    """Return one side of a changed-fact pair, optionally with an explicit answer."""
    s = ('train', 'validation', 'confirmation').index(split)
    if family not in _FAMILIES or index < 0:
        raise ValueError('Expected tracking, arithmetic or logic and a nonnegative index')
    pair, side = divmod(index, 2)
    pair_id = f'{split}:{family}:{pair}'
    prompt, answer = _FAMILIES[family](Random(pair_id), s, side, direct)
    return {
        'tools': [],
        'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}],
        'execution': {'schema_id': family, 'task_id': f'{pair_id}:{side}', 'pair_id': pair_id},
    }
