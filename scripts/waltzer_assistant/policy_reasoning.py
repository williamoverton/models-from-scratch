"""Paired reasoning problems with all evidence in the user's own messages."""

from random import Random

from policy_lessons import NAMES, WORDS


def _trio(case, pool):
    """Walk distinct ordered triples without storing a history of generated prompts."""
    # The prime stride is coprime to each pool size and its next two smaller sizes.
    remaining = list(pool)
    rank = case * 7919
    result = []
    for _ in range(3):
        rank, position = divmod(rank, len(remaining))
        result.append(remaining.pop(position))
    return result


def _approval(case, flip, rng):
    """Resolve a prerequisite shared by two otherwise independent jobs."""
    lead, a, b = _trio(case, NAMES)
    project = rng.choice(['poster', 'brochure', 'menu', 'newsletter', 'catalog', 'booklet'])
    facts = (f'{lead} must approve the {project} before either review can start. '
             f'{a} checks the text and {b} checks the pictures. We need both checks to print.')
    first = ('Whose approval unlocks both reviews? Just the name.', lead)
    done, missing = ('text', b) if flip else ('pictures', a)
    question = (f'Approval is in and only the {done} check is done. '
                'Who still needs to act before we can print? Name only.')
    return facts, first, (question, missing)


def _diagnosis(case, flip, rng):
    """Distinguish two faults by testing a component in isolation."""
    a, b, tester = _trio(case, NAMES)
    device, part = rng.choice([('radio', 'battery'), ('monitor', 'cable'), ('lamp', 'bulb'),
                               ('printer', 'cord'), ('speaker', 'adapter')])
    claims = [f'{a} blames the {part}.', f'{b} blames the {device} itself.']
    rng.shuffle(claims)
    facts = f'{claims[0]} {claims[1]} Exactly one is faulty. {tester} has a perfect test for the {part}.'
    first = (f'Who suspects the {device} itself? Name only.', b)
    result, who, fault = ('passes', b, device) if flip else ('fails', a, part)
    return facts, first, (f'The {part} {result} the test. Who was right and why?',
                          f'{who}. The {part} {result}, so the {fault} is faulty.')


def _connection(case, flip, rng):
    """Choose the last feasible departure, accounting for time in transit."""
    origin, early, late = (word.title() for word in _trio(case, WORDS))
    start = rng.randint(5, 15)
    gap, trip = rng.randint(5, 12), rng.randint(10, 20)
    facts = (f'From {origin}, the {late} bus leaves at 9:{start + gap:02} and the {early} bus '
             f'at 9:{start:02}. Both take {trip} minutes to reach school.')
    first = ('Which bus leaves earlier? Just its name.', early)
    cutoff = start + gap + trip - flip
    question = f'I want the latest bus that gets me there by 9:{cutoff:02}, inclusive. Give just its name.'
    return facts, first, (question, early if flip else late)


def _loan(case, flip, rng):
    """Separate physical custody from legal ownership after a sale or loan."""
    owner, borrower, friend = _trio(case, NAMES)
    item = rng.choice(['bike', 'tent', 'guitar', 'drill', 'suitcase', 'coat', 'kayak', 'tablet'])
    facts = f'{owner} owns a {item} and lends it to {borrower}. {borrower} returns it to {owner}.'
    first = (f'Who borrowed the {item}? Just the name.', borrower)
    action = 'sells' if flip else 'lends'
    why = 'The sale transfers ownership' if flip else 'A loan does not transfer ownership'
    return facts, first, (f'{owner} then {action} it to {friend}. Who owns it now? Explain briefly.',
                          f'{friend if flip else owner}. {why}.')


def _tournament(case, flip, rng):
    """Follow a knockout result expressed from either player's perspective."""
    a, b, c = _trio(case, NAMES)
    sport = rng.choice(['chess', 'tennis', 'darts', 'pool', 'badminton', 'squash'])
    qualifier = rng.choice([f'{b} lost to {a}', f'{a} beat {b}'])
    facts = (f'In our {sport} tournament, {c} goes straight to the final. '
             f'{qualifier} in the only qualifying match. Its winner faces {c}.')
    first = ('Who qualified by winning a match? Only the name.', a)
    player, opponent = rng.choice([(c, a), (a, c)])
    result = 'lost' if flip else 'won'
    return facts, first, (f'{player} {result} the final. Who is the champion? Reply with the name only.',
                          opponent if flip else player)


def _draw(case, flip, rng):
    """Use the worst possible draw rather than the average or best case."""
    x, y, z = _trio(case, WORDS)
    small, large, extra = rng.randint(2, 5), rng.randint(6, 9), rng.randint(1, 5)
    facts = (f'A bag contains only these cards: {small} marked {x}, {large} marked {y} and '
             f'{extra} marked {z}. I draw blindly without replacement.')
    first = (f'Which marking is more common, {x} or {y}? One word.', y)
    goal, others = (x, large + extra) if flip else (y, small + extra)
    return facts, first, (f'How many draws do I need to guarantee at least one {goal}? Give the minimum and why.',
                          f'{others + 1}. I could draw all {others} other cards first.')


def _implication(case, flip, rng):
    """Distinguish a necessary condition from a sufficient one."""
    club, badge, room = (word.title() for word in _trio(case, WORDS))
    name = rng.choice(NAMES)
    facts = (f'Every member of Club {club} gets a {badge} badge. Everyone with that badge '
             f'has access to the {room} room. These are the only facts about the rules.')
    first = ('What badge do members get? Give its one-word name.', badge)
    if flip:
        return facts, first, (f'{name} has room access. Does that prove membership? Explain briefly.',
                              'No. The rules do not exclude nonmembers from the room.')
    return facts, first, (f'{name} is a member. Does that prove room access? Explain briefly.',
                          f'Yes. {name} gets the {badge} badge, which grants access.')


def _ballot(case, flip, rng):
    """Contrast adding one ballot with moving one vote between candidates."""
    a, b, voter = _trio(case, NAMES)
    votes = rng.randint(4, 25)
    lead = rng.choice([1, 2])
    facts = (f'Only {a} and {b} are running. {b} has {votes} votes and {a} has {votes + lead}. '
             f'{voter} voted for {a}.')
    first = ('Who leads right now? Name only.', a)
    change = f'{voter} switches to {b}' if flip else f'One new voter backs {b}'
    # A switched vote closes the gap by two; a new vote closes it by one.
    margin = lead - (2 if flip else 1)
    leader = 'tie' if margin == 0 else (a if margin > 0 else b)
    return facts, first, (f'{change}. Nothing else changes. Give only the name of the leader or tie.', leader)


_TASKS = (_approval, _diagnosis, _connection, _loan, _tournament, _draw, _implication, _ballot)


def episode(index: int) -> dict:
    """Interleave direct questions and follow-ups, keeping each pair's setup fixed."""
    row, slot = divmod(index, len(_TASKS))
    case, flip = divmod(row, 2)
    task = _TASKS[slot]
    setup = case * len(_TASKS) + slot
    # Step each task by one: stepping by eight would restrict the first role to 11 of 44 words.
    facts, (opening, initial), (question, answer) = task(case, bool(flip), Random(setup))
    checked = task in (_approval, _connection, _tournament, _ballot)
    turns = []
    if (case + slot) % 2:
        turns.append({'user': f'{facts} {opening}', 'answer': initial})
    else:
        question = f'{facts} {question}'
    turns.append({'user': question, 'answer': answer, 'checked': checked})
    return {'id': f'logic-{index}', 'family': f'logic{task.__name__}', 'turns': turns}
