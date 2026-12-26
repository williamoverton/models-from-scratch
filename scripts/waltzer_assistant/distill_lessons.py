"""Short, self-contained text lessons for distill_seeds.py. No external facts or actions."""

NAMES = ['Ada', 'Ben', 'Clara', 'David', 'Eve', 'Felix', 'Grace', 'Hassan', 'Iris', 'Jack', 'Kai', 'Leo',
         'Maya', 'Nadia', 'Oscar', 'Priya', 'Rosa', 'Sam', 'Theo', 'Uma', 'Victor', 'Wendy', 'Yara', 'Zoe',
         'Alex', 'Noah', 'June', 'Lily', 'Max', 'Luis', 'Chloe', 'James']


def history(*texts):
    """Alternate speakers, starting with the user."""
    return [{'role': ('user', 'assistant')[i % 2], 'content': text} for i, text in enumerate(texts)]


def ranking(rng):
    """Present two edges of an ordered chain in either direction and order."""
    low, middle, high = rng.sample(NAMES, 3)
    more, less = rng.choice([
        ('is taller than', 'is shorter than'), ('arrived later than', 'arrived earlier than'),
        ('is older than', 'is younger than'), ('ran faster than', 'ran slower than'),
        ('earned more than', 'earned less than'), ('scored higher than', 'scored lower than'),
        ('lives farther from school than', 'lives closer to school than'),
    ])
    facts = [rng.choice([f'{a} {less} {b}.', f'{b} {more} {a}.'])
             for a, b in [(low, middle), (middle, high)]]
    rng.shuffle(facts)
    first, last, relation = rng.choice([(high, low, more), (low, high, less)])
    task, answer = rng.choice([
        ('Who is in the middle of this ranking? Name only.', middle),
        (f'Who {relation} both others? Explain briefly.',
         f'{first} {relation} {middle}, who {relation} {last}. So the answer is {first}.'),
        (f'Compare {low} and {high} in one sentence without mentioning anyone else.',
         f'{low} {less} {high}.'),
        (f'Start with whoever {relation} both others and list all three in order, separated by commas.',
         f'{first}, {middle}, {last}'),
    ])
    if rng.randrange(2):
        question = f'{facts[0]} {facts[1]} List the three names alphabetically.'
        return history(question, ', '.join(sorted((low, middle, high))), task), answer, None
    return history(' '.join([*facts, task])), answer, None


def exchange(rng):
    """Track an object or an owner through two transfers, including an uninvolved person."""
    people = rng.sample(NAMES, 4)
    objects = rng.sample(['camera', 'ticket', 'key', 'map', 'umbrella', 'notebook', 'radio',
                          'scarf', 'mug', 'ball', 'watch', 'pen', 'hat'], 4)
    facts = [f'{p} has the {o}.' for p, o in zip(people, objects)]
    rng.shuffle(facts)
    a, b, c, _ = people
    changes = rng.choice([
        f'{a} and {b} trade items. Then {b} swaps with {c}.',
        f'First {b} exchanges items with {a}, then {c} trades with {b}.',
    ])
    x, y, z, spare = objects
    owner = rng.choice(people)
    item = dict(zip(people, [y, z, x, spare]))[owner]
    question, answer = rng.choice([
        (f'Who ended up with the {item}?', f'{owner} has the {item} now.'),
        (f'What is {owner} holding now? Just the noun.', item),
        (f'Where did the {item} go? List all holders in order, separated by commas.',
         {x: f'{a}, {b}, {c}', y: f'{b}, {a}', z: f'{c}, {b}', spare: people[3]}[item]),
    ])
    if rng.randrange(2):
        who, what = rng.choice(list(zip(people, objects)))
        prompt = ' '.join([*facts, f'Who starts with the {what}?'])
        return history(prompt, who, f'{changes} {question}'), answer, None
    return history(' '.join([*facts, changes, question])), answer, None


def arithmetic(rng):
    """Two independent signed changes. The extra inventory is never part of the calculation."""
    item, other = rng.sample(['tickets', 'apples', 'envelopes', 'chairs', 'candles', 'books',
                              'oranges', 'cups', 'plates', 'boxes', 'bags'], 2)
    # The existing subtotal and focus panels reserve operand triples starting at 5..32.
    start, distractor = rng.sample(range(33, 90), 2)
    first, second = rng.sample([*range(-9, -1), *range(2, 10)], 2)
    middle = start + first
    total = middle + second
    plan = f'{start}{first:+}={middle};{middle}{second:+}'
    events = []
    for change in (first, second):
        verb = rng.choice(['bought', 'received', 'picked up']) if change > 0 else rng.choice(['sold', 'gave away', 'lost'])
        events.append(f'{verb} {abs(change)} {item}')
    initial = [f'{start} {item}', f'{distractor} {other}']
    rng.shuffle(initial)
    story = f'I had {initial[0]} and {initial[1]}. I {events[0]} and then {events[1]}.'
    task, answer = rng.choice([
        (f'How many {item} do I have now? Number only.', str(total)),
        (f'How many {item} are left?', f'You have {total} {item} left.'),
        (f'Show how to calculate my final number of {item}.',
         f'{start}{first:+} = {middle}. Then {middle}{second:+} = {total}, leaving you with {total} {item}.'),
    ])
    if rng.randrange(2):
        prompt = f'I had {initial[0]} and {initial[1]}. List the quantities as two bullet points.'
        previous = f'- {initial[0]}\n- {initial[1]}'
        return history(prompt, previous, f'I {events[0]} and then {events[1]}. {task}'), answer, plan
    return history(f'{story} {task}'), answer, plan


def appointment(rng):
    """A complete draft and facts that a later request can selectively revise or leave behind."""
    event = rng.choice(['book club', 'choir practice', 'lunch', 'the workshop', 'the interview',
                        'the rehearsal', 'chess club', 'the fundraiser', 'the tour', 'the reunion'])
    day, new_day = rng.sample(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'], 2)
    place, new_place = rng.sample(['library', 'park', 'cafe', 'museum', 'station', 'school',
                                   'theater', 'studio', 'gallery', 'hotel'], 2)
    name = rng.choice(NAMES)
    request = rng.choice([f'Write a reminder for {name}', f'Draft a quick text to {name}', f'Help me remind {name}'])
    prompt = f'{request} about {event} on {day} at the {place}.'
    draft = rng.choice([f'Hi {name}, see you at the {place} on {day} for {event}!',
                        f'{name}, just a reminder about {event} at the {place} on {day}.'])
    return prompt, draft, event, name, day, new_day, place, new_place


def revision(rng):
    """Change a field and the output request; preserve only the relevant earlier details."""
    prompt, draft, event, name, day, new_day, place, new_place = appointment(rng)
    request, answer = rng.choice([
        (f'It moved to {new_day}. Give me just the new day and original venue, separated by a comma.',
         f'{new_day}, {place}'),
        (f'Actually, at the {new_place}. Can you ask if that works instead? Include the day.',
         f'{name}, does {event} at the {new_place} on {day} work for you?'),
        (f'Change it to {new_day} at the {new_place}. Write a subject line without the name.',
         f'{event.capitalize()} on {new_day} at the {new_place}'),
        (f'Make that {new_day}. Write a quick apology for the change and mention both days.',
         f'Sorry, {name}, we had to move {event} at the {place} from {day} to {new_day}.'),
        (f'Use the {new_place} instead. I need three lines: event, day, venue. No labels.',
         f'{event}\n{day}\n{new_place}'),
    ])
    return history(prompt, draft, request), answer, None


def selection(rng):
    """Apply both a categorical and a numerical constraint; each alone admits a distractor."""
    noun, attribute, alternate, unit = rng.choice([
        ('room', 'a balcony', 'no balcony', 'per night'), ('bike', 'a basket', 'no basket', 'per day'),
        ('apartment', 'parking', 'no parking', 'per night'), ('tour', 'lunch', 'no lunch', 'per person'),
        ('ticket', 'a seat', 'standing room only', 'per person'), ('tent', 'a porch', 'no porch', 'per day'),
    ])
    limit = rng.randint(25, 99)
    cheap, cost = rng.sample(range(10, limit + 1), 2)
    expensive = limit + rng.randint(1, 25)
    options = [f'${cost} with {attribute}', f'${cheap} ({alternate})', f'${expensive} with {attribute}']
    rng.shuffle(options)
    request = rng.choice([f'I need {attribute} and can spend at most ${limit} {unit}.',
                          f'My limit is ${limit} {unit}. I also need {attribute}.'])
    article = 'an' if noun == 'apartment' else 'a'
    prompt = f'Help me choose {article} {noun}. {request} The options are: {", ".join(options)}.'
    task, answer = rng.choice([
        ('Give the price only, including the dollar sign.', f'${cost}'),
        ('Which works and why?', f'The ${cost} {noun} includes {attribute} and fits your ${limit} budget.'),
        ('Why is only one suitable?', (f'The ${cheap} option has {alternate} and ${expensive} is over budget. '
                                       f'That leaves the ${cost} {noun}.')),
    ])
    if rng.randrange(2):
        first = f'Help me choose {article} {noun}. {request} What are my two requirements?'
        previous = f'You need {attribute} and a price of at most ${limit} {unit}.'
        return history(first, previous, f'Here are the options: {", ".join(options)}. {task}'), answer, None
    return history(f'{prompt} {task}'), answer, None


def callback(rng):
    """Retrieve a suggestion made only by the assistant, sometimes across an unrelated exchange."""
    occasion = rng.choice(['a new cafe', 'a hiking group', 'a tiny bookshop', 'a local band', 'our team',
                           'a holiday cabin', 'the youth club', 'my boat', 'a racehorse', 'our magazine'])
    adjective = rng.choice(['Red', 'Blue', 'Silver', 'Copper', 'Green', 'Golden', 'Little', 'Hidden', 'Quiet'])
    noun = rng.choice(['Harbour', 'Owl', 'Orchard', 'River', 'Orchid', 'Peak', 'Grove', 'Finch', 'Trail', 'Bear'])
    name = f'{adjective} {noun}'
    prompts = [f'Suggest a two-word name for {occasion}.', rng.choice([name, f'How about {name}?'])]
    if rng.randrange(3):
        prompt, draft, *_ = appointment(rng)
        prompts.extend((prompt, draft))
    task, answer = rng.choice([
        (f'Back to {occasion}. What name did you suggest? Just the name.', name),
        ('Use your name idea as a web address ending in .org, lowercase, no spaces. Just the address.',
         f'{adjective.lower()}{noun.lower()}.org'),
        ('Can I have your suggested name in capital letters, one word per line?', f'{adjective.upper()}\n{noun.upper()}'),
        (f'Use that name for {occasion} in a welcome sign. Keep it short.', f'Welcome to {name}!'),
        ('I like the second word of that name. What is it?', noun),
    ])
    return history(*prompts, task), answer, None


def rules(rng):
    """Require two independent facts. Balance allowed/denied without a fixed answer vocabulary."""
    who, other = rng.sample(NAMES, 2)
    activity, condition = rng.choice([
        ('enter the lab', 'a badge'), ('borrow a book', 'a library card'), ('rent a boat', 'a permit'),
        ('join the hike', 'a signed form'), ('ride the coaster', 'a ticket'), ('use the workshop', 'a pass'),
    ])
    limit = rng.randint(8, 24)
    old_enough, has_item = rng.choice([(True, True)] * 3 + [(False, True), (True, False), (False, False)])
    age = limit + rng.randint(0, 5) if old_enough else limit - rng.randint(1, 5)
    rule = f'To {activity}, you must be at least {limit} and have {condition}. There are no other rules.'
    facts = [f'{who} is {age}.', f'{other} is {rng.randint(8, 29)}.',
             f'{who} {"has" if has_item else "does not have"} {condition}.']
    rng.shuffle(facts)
    allowed = old_enough and has_item
    why = (f'{who} meets both requirements.' if allowed else
           f'{who} is under {limit}.' if not old_enough else f'{who} does not have {condition}.')
    yes, no = rng.choice([('yes', 'no'), ('PASS', 'FAIL'), ('allowed', 'denied')])
    decision = yes if allowed else no
    instruction, answer = rng.choice([
        (f'Use only {yes} or {no}.', decision),
        (f'Write {yes} or {no}, then give a reason.', f'{decision}. {why}'),
    ])
    request = ' '.join([*facts, f'Can {who} {activity}?', instruction])
    if rng.randrange(2):
        return history(f'{rule} What do I need to bring?', f'You need {condition}.', request), answer, None
    return history(f'{rule} {request}'), answer, None
