"""Everyday conversations with example replies, not exact wording requirements."""

from random import Random

from policy_lessons import NAMES

DAYS = ('Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday')
EVENTS = ('book swap', 'fundraiser', 'rehearsal', 'workshop', 'picnic', 'group walk',
          'potluck', 'clothing drive', 'chess tournament', 'craft fair', 'dance class')
ITEMS = ('camera', 'bike', 'tent', 'cooler', 'drill', 'guitar', 'suitcase', 'tripod',
         'projector', 'ladder', 'backpack', 'sewing machine', 'toolbox', 'pump')
JOBS = ('bring snacks', 'print the flyers', 'set up chairs', 'take photos', 'welcome guests',
        'collect donations', 'pack up', 'bring drinks', 'put up signs', 'check tickets')


def _note(rng, recipient, replacement, day):
    """Revise one detail at a time while preserving the original form."""
    event = rng.choice(EVENTS)
    time = rng.choice(('noon', '10 am', '3 pm', '6 pm', '9 am', '4 pm'))
    new_day = rng.choice([d for d in DAYS if d != day])
    yield (f'Invite {recipient} to the {event} on {day} at {time}. One question, use their name.',
           f'{recipient}, can you come to the {event} on {day} at {time}?')
    yield (f'We moved it to {new_day}. Update the invite, same time.',
           f'{recipient}, can you come to the {event} on {new_day} at {time}?')
    if rng.randrange(2):
        yield (f'Now write one for {replacement} instead. Keep the new date.',
               f'{replacement}, can you come to the {event} on {new_day} at {time}?')
    else:
        yield (f'Ask if they can bring {replacement} along too. Still one question.',
               f'{recipient}, can you bring {replacement} with you to the {event} on {new_day} at {time}?')


def _voice(rng, user, friend, day):
    """Distinguish a first-person draft from the assistant's own voice."""
    item = rng.choice(ITEMS)
    yield (f"I'm {user}. I borrowed a {item} from {friend}. Draft a signed text saying I'll return it on {day}.",
           f"Hi {friend}, I'll return your {item} on {day}. Thanks! - {user}")
    if rng.randrange(2):
        yield ('Outside the draft, who does “I” refer to in my promise?',
               f'It means you, {user}. You promised to return the {item}.')
        yield ('And what part are you playing here?',
               f"I'm helping you write the text, not returning the {item}.")
    else:
        yield (f'How might {friend} reply if they need it back sooner? Address me by name.',
               f'{user}, could I get my {item} back before {day}?')
        yield ('Who borrowed what? Answer as yourself now.',
               f'You borrowed a {item} from {friend}.')


def _handoff(rng, first, second, day):
    """Apply a swap to a roster, then change the audience."""
    job, other = rng.sample(JOBS, 2)
    event = rng.choice(EVENTS)
    request = (f'For the {event} on {day}, {first} will {job} and {second} will {other}. '
               'Write a short reminder for both of them.')
    yield request, f'{day} at the {event}: {first}, please {job}. {second}, please {other}.'
    person, task = rng.choice(((first, other), (second, job)))
    yield (f"They've traded jobs. Write just the reminder for {person}, including the day.",
           f'{person}, please {task} at the {event} on {day}.')


def _choice(rng, guest, host, day):
    """Choose for a guest and explain the choice to the host."""
    preference, good, poor, reason = rng.choice([
        ('avoids stairs', 'step-free booth', 'upstairs with no lift', 'there are no stairs to climb'),
        ('wants a quiet table', 'quiet corner', 'next to the speakers', 'it should be less noisy'),
        ('wants to sit outdoors', 'open patio', 'indoor booth', "it's outside"),
        ('prefers shade', 'covered terrace', 'sunny deck', 'it offers shade'),
        ('likes watching the cooks', 'table facing the kitchen', 'private room', 'it gives a view of the cooks'),
        ('wants a sea view', 'ocean view table', 'garden view table', 'it overlooks the water'),
    ])
    a, b = rng.sample((good, poor), 2)
    request = (f'{host} is booking lunch for {day}. {guest} {preference}. Which would suit {guest} better: '
               f'{a} or {b}? Why?')
    yield request, f'The {good}, because {reason}.'
    if rng.randrange(2):
        follow = ("Ask the person booking for the table that suits the guest's preference. "
                  'Mention the guest and the day, but skip the explanation.')
        yield follow, f'{host}, could you book the {good} for {guest} on {day}?'
    else:
        yield ("Ask the guest directly about the option that meets their preference. Include the day.",
               f'{guest}, would the {good} work for you on {day}?')


def _interruption(rng, owner, neighbor, day):
    """Resume either of two unrelated threads after an interruption."""
    item = rng.choice(ITEMS)
    place = rng.choice(('garage', 'shed', 'hall closet', 'attic', 'basement', 'spare room'))
    event = rng.choice(EVENTS)
    yield (f"I found {owner}'s {item} in the {place}. Draft a quick text to let them know.",
           f'Hi {owner}, I found your {item} in the {place}.')
    yield (f"Different topic: {neighbor} invited me to a {event} on {day}. How can I politely decline?",
           f"Thanks for inviting me, {neighbor}. I'll pass on the {event} this time.")
    if rng.randrange(2):
        yield ('Back to the item I found. Offer to drop it off tonight instead of saying where it was.',
               f'Hi {owner}, I found your {item}. Can I drop it off tonight?')
    else:
        yield ('Actually I want to go. Accept the invitation and ask what time it starts.',
               f"Thanks, {neighbor}! I'd love to come. What time does the {event} start on {day}?")


def _conflict(rng, friend, colleague, day):
    """Use a private commitment to propose a time without disclosing it."""
    activity = rng.choice(('play tennis', 'have coffee', 'go swimming', 'study', 'go hiking'))
    free = rng.choice([d for d in DAYS if d != day])
    a, b = rng.sample((day, free), 2)
    request = (f'I promised to cover a full shift for {colleague} on {day}. My only free day is {free}. '
               f'{friend} wants to {activity} on {a} or {b}. What works and why?')
    yield request, f"{free} works. You're covering for {colleague} on {day}."
    yield (f'Put that in a text to {friend}. Suggest the activity and day without explaining my schedule.',
           f'Hi {friend}, want to {activity} on {free}?')


_DIALOGUES = (_note, _voice, _handoff, _choice, _interruption, _conflict)


def episode(index: int) -> dict:
    """Interleave conversations and vary details independently of the cast."""
    case, kind = divmod(index, len(_DIALOGUES))
    # Walk ordered pairs and weekdays without replacement. The stride is coprime
    # to 43 * 42 * 7 and mixes the cast even in short runs.
    pair, day = divmod(case * 1013 + kind, len(DAYS))
    group, first = divmod(pair, len(NAMES))
    second = (first + 1 + group % (len(NAMES) - 1)) % len(NAMES)
    make = _DIALOGUES[kind]
    turns = list(make(Random(index), NAMES[first], NAMES[second], DAYS[day]))
    # Include targets for the original requests as well as their revisions.
    if case % 5 < 2:
        turns = turns[:1 + case % 5]
    return {'id': f'dialogue-{index}', 'family': f'draft{make.__name__}',
            'turns': [{'user': user, 'answer': answer, 'checked': False} for user, answer in turns]}
