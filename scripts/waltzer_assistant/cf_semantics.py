"""Deterministic contrasts in factual reading, strict ordering and role lookup."""

from random import Random

_TRAIN_NAMES = ('Ada', 'Ben', 'Cora', 'Dan', 'Eve', 'Finn', 'Gia', 'Hugo',
                'Iris', 'Jay', 'Kim', 'Leo', 'Mia', 'Nate', 'Opal', 'Paul')
_DEV_NAMES = ('Ruth', 'Seth', 'Tia', 'Umar', 'Vera', 'Will', 'Xena', 'Yuri',
              'Zara', 'Bram', 'Cleo', 'Drew', 'Elle', 'Gus', 'Hope', 'Ivan')

# Shared activity, exclusive event, question verb phrase.
_TRAIN_EVENTS = (
    ('sorted the mail', 'stamped the parcel', 'stamp the parcel'),
    ('read the draft', 'signed the letter', 'sign the letter'),
    ('set the table', 'poured the tea', 'pour the tea'),
    ('washed the brushes', 'painted the fence', 'paint the fence'),
    ('packed the tent', 'carried the stove', 'carry the stove'),
    ('checked the tires', 'drove the van', 'drive the van'),
)
_DEV_EVENTS = (
    ('rehearsed the duet', 'played the piano', 'play the piano'),
    ('inspected the hive', 'collected the honey', 'collect the honey'),
    ('toured the gallery', 'bought the sculpture', 'buy the sculpture'),
    ('studied the fossils', 'sketched the skull', 'sketch the skull'),
)

# Inverse predicates must express the same strict, transitive order.
_TRAIN_ORDERS = (
    ('In the race', 'finished ahead of', 'finished behind'),
    ('On the quiz', 'scored higher than', 'scored lower than'),
    ('At the party', 'arrived earlier than', 'arrived later than'),
    ('In the queue', 'stood in front of', 'stood behind'),
    ('At the auction', 'paid more than', 'paid less than'),
)
_DEV_ORDERS = (
    ('During the hike', 'walked farther than', 'walked a shorter distance than'),
    ('In the election', 'received more votes than', 'received fewer votes than'),
    ('At the recital', 'performed before', 'performed after'),
)

_TRAIN_ROLES = (
    ('packed', 'blanket', 'lantern'), ('fixed', 'lock', 'hinge'),
    ('delivered', 'cake', 'bread'), ('borrowed', 'atlas', 'novel'),
    ('planted', 'mint', 'sage'), ('cleaned', 'sink', 'mirror'),
)
_DEV_ROLES = (
    ('tuned', 'violin', 'cello'), ('catalogued', 'coin', 'vase'),
    ('fed', 'pony', 'goat'), ('designed', 'poster', 'banner'),
)


def group(split: str, index: int) -> list[dict]:
    """Return three pairs with fixed presentation and opposite labels per pair."""
    train = split == 'train'
    rng = Random(f'semantics:{split}:{index}')
    names = _TRAIN_NAMES if train else _DEV_NAMES
    rows = []

    def pair(task, cases):
        """Hold the menu and dialogue structure fixed while the correct answer changes."""
        dialogue = rng.choice((True, False))
        tools = rng.sample([
            {'name': 'get_weather', 'description': 'Look up a forecast.', 'parameters': ['city']},
            {'name': 'set_timer', 'description': 'Start a countdown.', 'parameters': ['minutes']},
            {'name': 'convert_units', 'description': 'Convert a measurement.', 'parameters': ['value', 'unit']},
        ], rng.randrange(4))
        if task != 'role' and cases[0][2] == 'NO':
            cases.reverse()
        if (index + (task == 'order')) % 2:
            cases.reverse()
        for facts, question, answer, plan in cases:
            if dialogue:
                messages = [
                    {'role': 'user', 'content': facts},
                    {'role': 'assistant', 'content': 'Got it.' if train else 'Understood.'},
                    {'role': 'user', 'content': question},
                ]
            else:
                messages = [{'role': 'user', 'content': f'{facts} {question}'}]
            rows.append({'task': f'semantics_{task}', 'tools': tools, 'messages': messages,
                         'plan': plan, 'target': {'role': 'assistant', 'content': answer}})

    def binary(question):
        return rng.choice((f'{question} Answer YES or NO only.', f'YES or NO only: {question}') if train else
                          (f'{question} Give just YES or NO.', f'Reply with YES or NO and nothing else. {question}'))

    a, b = rng.sample(names, 2)
    subject = rng.choice((a, b))
    shared, action, verb = rng.choice(_TRAIN_EVENTS if train else _DEV_EVENTS)
    if train:
        background = f'{a} and {b} {shared}.'
        event = rng.choice(('Only {} ', 'Nobody except {} ')) + action + '.'
        question = binary(rng.choice((f'Did {subject} {verb}?', f'Was it {subject} who {action}?')))
    else:
        background = f'Both {a} and {b} {shared}.'
        event = rng.choice(('{} alone ', 'Exactly one person, {}, ')) + action + '.'
        question = binary(rng.choice((f'Is it true that {subject} {action}?', f'Can we say {subject} {action}?')))
    layout = rng.choice(('{0} {1}', '{1} {0}'))
    pair('event', [
        (layout.format(background, event.format(actor)), question, 'YES' if actor == subject else 'NO',
         f'actor {actor} compare {subject}')
        for actor in (a, b)
    ])

    a, middle, b = rng.sample(names, 3)
    setting, forward, backward = rng.choice(_TRAIN_ORDERS if train else _DEV_ORDERS)
    inverse = rng.choice((True, False))
    claim = f'{a} {backward if inverse else forward} {b}'
    question = binary(rng.choice((f'Is this true: {claim}?', f'Does it follow that {claim}?')) if train else
                      rng.choice((f'Is the statement "{claim}" correct?', f'Do the results imply that {claim}?')))
    reverse_first, reverse_second, swap = rng.choices((True, False), k=3)
    cases = []
    for first, last in ((a, b), (b, a)):
        left = f'{middle} {backward} {first}' if reverse_first else f'{first} {forward} {middle}'
        right = f'{last} {backward} {middle}' if reverse_second else f'{middle} {forward} {last}'
        if swap:
            left, right = right, left
        facts = f'{setting}, {left}. {right}.' if train else f'{setting}, {left}, and {right}.'
        cases.append((facts, question, 'YES' if (first == a) != inverse else 'NO',
                      f'order {first} {middle} {last}'))
    pair('order', cases)

    a, b = rng.sample(names, 2)
    action, x, y = rng.choice(_TRAIN_ROLES if train else _DEV_ROLES)
    if train:
        facts = rng.choice((f'{a} {action} the {x}. {b} {action} the {y}.',
                            f'{a} {action} the {x}, while {b} {action} the {y}.'))
        prompt = rng.choice(('Who ' + action + ' the {}? Just the name.',
                             'Give only the name of the person who ' + action + ' the {}.'))
    else:
        facts = rng.choice((f'The {x} was {action} by {a}. The {y} was {action} by {b}.',
                            f'{a} {action} the {x} and {b} did the same for the {y}.'))
        prompt = rng.choice(('Which person ' + action + ' the {}? A name only, please.',
                             'The {} was ' + action + ' by whom? Return just their name.'))
    pair('role', [(facts, prompt.format(item), actor, f'find actor for {item}')
                  for item, actor in ((x, a), (y, b))])
    return rows
