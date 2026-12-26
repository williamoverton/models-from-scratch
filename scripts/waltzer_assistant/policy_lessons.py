"""Short tool-free dialogues. Reference answers are labels, never rollout history."""

from random import Random

import distill_lessons as lessons

# Different people and objects from the dialogue development panel.
NAMES = ['Ada', 'Clara', 'David', 'Felix', 'Grace', 'Hassan', 'Iris', 'Jack', 'Kai', 'Maya', 'Nadia',
         'Oscar', 'Priya', 'Rosa', 'Theo', 'Victor', 'Wendy', 'Yara', 'Alex', 'Noah', 'June', 'Lily',
         'Luis', 'Chloe', 'James', 'Nico', 'Tessa', 'Milan', 'Farah', 'Joel', 'Kira', 'Ravi', 'Omar',
         'Lina', 'Hugo', 'Finn', 'Cora', 'Paul', 'Oliver', 'Tia', 'Gita', 'Hanna', 'Arthur']
WORDS = ['acorn', 'bay', 'brook', 'cabin', 'cedar', 'cloud', 'coral', 'field', 'flute', 'garden', 'gold',
         'harbor', 'hedge', 'ladder', 'lily', 'lemon', 'marble', 'meadow', 'moss', 'oak', 'peach', 'pearl',
         'pebble', 'pond', 'river', 'sail', 'shell', 'stone', 'trail', 'tree', 'valley', 'violin', 'wheel',
         'willow', 'wind', 'winter', 'wolf', 'copper', 'tower', 'pen', 'chair', 'window', 'dune', 'glass']


def _turn(user, answer, **labels):
    """Keep the request separate from the verifier and any checked calculation."""
    return {'user': user, 'answer': answer, **labels}


def target(turn: dict, messages: list[dict]) -> str:
    """For a quotation, keep the student's spelling, case and attached punctuation."""
    if 'recall' in turn:
        words = messages[1]['content'].split()
        return words[turn['recall']]
    return turn['answer']


def _detour(rng):
    """Interrupt a topic with an independently answerable question."""
    a, b = rng.sample(range(2, 20), 2)
    x, y = rng.sample(WORDS, 2)
    return rng.choice([
        _turn(f'Quick aside: what is {a} plus {b}? Just the number.', str(a + b)),
        _turn(f'Which is smaller, {a} or {b}? Digits only.', str(min(a, b))),
        _turn(f'Which comes first in a dictionary, {x} or {y}? One word.', min(x, y)),
        _turn(f'Write {x} in capitals, nothing else.', x.upper()),
        _turn(f'Unrelated: how many letters are in {y}? Give a number.', str(len(y))),
        _turn(f'Please transcribe the parcel number {a}{b} without any other text.', f'{a}{b}'),
    ])


def _quotation(rng, variant, other):
    """Ask for an actual word of the prior response rather than the intended one."""
    a, b, c = rng.sample(WORDS, 3)
    first = rng.choice([
        _turn(f'Put these in alphabetical order with spaces only: {a}, {b}, {c}.',
              ' '.join(sorted([a, b, c]))),
        _turn(f'Reverse the order of these words, using single spaces: {a} {b} {c}', f'{c} {b} {a}'),
        _turn(f'Make a two-word label from {a} and {b}, in that order. Leave out {c}. Label only.',
              f'{a} {b}'),
        _turn(f'Copy this line in uppercase without adding anything: {a} {b} {c}', f'{a} {b} {c}'.upper()),
    ])
    position = ('first', 'last')[other]
    question = rng.choice([
        f'Quote just the {position} word of your first reply, exactly as written.',
        f'Go back to your opening answer. Copy its {position} word only, including any punctuation.',
        f'What was the {position} word you wrote in response to my first message? Copy it verbatim.',
    ])
    index = -1 if other else 0
    return [first, _detour(rng), _turn(question, first['answer'].split()[index], recall=index)]


def _instruction(rng, variant, other):
    """Change the selection rule or format while preserving the original facts."""
    a, b, c = rng.sample(WORDS, 3)
    if variant % 3 == 0:
        first = _turn(f'The options are {a}, {b}, {c}. Give only the middle option.', b)
        follow = (_turn('Which option was second? Just the word.', b),
                  _turn('Switch to the final option. Only the word.', c))[other]
    elif variant % 3 == 1:
        n, cutoff = rng.sample(range(10, 70), 2)
        first = _turn(f'If the score is above {cutoff}, write {a}. Otherwise write {b}. '
                      f'Score: {n}. One word only.', a if n > cutoff else b)
        new = cutoff + rng.choice([-3, -1, 1, 3])
        rule = ('above', 'below')[other]
        follow = _turn(f'New rule: write {a} for scores {rule} {cutoff} and {b} otherwise. '
                       f'Score: {new}. Just the label.', a if (new > cutoff) != other else b)
    else:
        first = _turn(f'Format {a}, {b} and {c} as one line in that order, joined by slashes. No spaces.',
                      f'{a}/{b}/{c}')
        follow = (_turn('Keep the original order but use one word per line instead. No bullets.',
                        f'{a}\n{b}\n{c}'),
                  _turn('Keep the slashes but reverse the original order. No spaces or extra text.',
                        f'{c}/{b}/{a}'))[other]
    return [first, follow]


def _fact(rng, variant, other):
    """Retrieve a user-provided detail after a detour, even if the opening reply was wrong."""
    a, b = rng.sample(NAMES, 2)
    x, y = rng.sample(WORDS, 2)
    person = (a, b)[other]
    detail = (x, y)[other]
    first, follow = rng.choice([
        (_turn(f'{a} chose the {x} emblem and {b} chose the {y} emblem. Who chose the {x}? Name only.', a),
         _turn(f'Back to the emblems: which one did {person} choose? One word.', detail)),
        (_turn(f'For the play, {a} has the {x} costume. The {y} costume is for {b}. '
               'List just the two actors in alphabetical order, separated by a comma.', ', '.join(sorted([a, b]))),
         _turn(f'Who did I say would wear the {detail} costume? Just the name.', person)),
        (_turn(f'Our teams are {x} and {y}. {b} leads {y}, while {a} leads {x}. '
               'Give only the team names separated by a slash in the order I introduced them.', f'{x}/{y}'),
         _turn(f'Remind me who leads {detail}. Name only.', person)),
    ])
    return [first, _detour(rng), follow]


def _reasoning(rng, variant, other):
    """Change the query on a fixed set of relations, opinions or permissions."""
    a, b, c = rng.sample(NAMES, 3)
    x, y = rng.sample(WORDS, 2)
    if variant % 4 == 0:
        edges = [rng.choice([f'{a} spoke before {b}.', f'{b} spoke after {a}.']),
                 rng.choice([f'{c} spoke after {b}.', f'{b} spoke before {c}.'])]
        rng.shuffle(edges)
        first = _turn(' '.join(edges) + ' Who spoke second? Name only.', b)
        follow = _turn(f'Who spoke {("first", "last")[other]}? Only the name.', (a, c)[other])
    elif variant % 4 == 1:
        first = _turn(f'{a} packed the {x} print in a tube and the {y} print in a box. '
                      f'{b} took the box and {c} took the tube. Who took the {x} print? Name only.', c)
        follow = _turn(f'Which print went with {(b, c)[other]}? Give just its one-word title.', (y, x)[other])
    elif variant % 4 == 2:
        good, bad = rng.sample(['lighting', 'music', 'acting', 'pacing', 'dialogue', 'ending'], 2)
        review = rng.choice([f'The {bad} was terrible, but I loved the {good}.',
                             f'I enjoyed the {good}. The {bad} really let me down.'])
        first = _turn(f'{a} reviewed the film {x.title()} {y.title()}: "{review}" '
                      f'Which aspect did {a} praise? One word.', good)
        follow = _turn(f'Did {a} like the {(good, bad)[other]}? Reply yes or no.', ('yes', 'no')[other])
    else:
        left, right = [a, b], [a, c]
        rng.shuffle(left)
        rng.shuffle(right)
        first = _turn(f'Only {left[0]} and {left[1]} can drive. Only {right[0]} and {right[1]} '
                      'are free tonight. Who can drive and is free tonight? Name only.', a)
        follow = (_turn('Who can drive but is not free tonight? Name only.', b),
                  _turn('Who is free tonight but cannot drive? Just the name.', c))[other]
    return [first, follow]


_FAMILIES = {'quotation': _quotation, 'instruction': _instruction, 'fact': _fact, 'reasoning': _reasoning}
_ORDER = (*_FAMILIES, 'arithmetic')


def episode(index: int) -> dict:
    """Interleave families and pair identical setups with contrasting final requests."""
    row, slot = divmod(index, len(_ORDER))
    family = _ORDER[slot]
    if family == 'arithmetic':
        messages, answer, plan = lessons.arithmetic(Random(index))
        turns = [_turn(messages[0]['content'], messages[1]['content'], checked=False)] if len(messages) > 1 else []
        turns.append(_turn(messages[-1]['content'], answer, plan=plan, checked=answer.isdigit()))
    else:
        # Train on intermediate turns too, not only the returns from a detour.
        block, offset = divmod(row, 7)
        standalone = offset == 6
        setup = row - offset % 2
        variant = block if standalone else block * 3 + offset // 2
        turns = _FAMILIES[family](Random(setup * len(_ORDER) + slot), variant, bool(offset % 2))
        if standalone:
            turns = turns[:2 if len(turns) == 3 and block % 2 else 1]
    return {'id': f'policy-{index}', 'family': family, 'turns': turns}
