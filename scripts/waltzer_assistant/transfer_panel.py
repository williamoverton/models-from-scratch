"""Original counterfactual pairs for offline evaluation only."""

from random import Random

# Each blank is the only change between the two requests.
_READING = {
    'validation': [
        ('The coach leaves at 8 from bay {}. Arrivals use bay 6. Which bay for departures? Number only.', '3', '9'),
        ('I ordered mint tea and a {} muffin. What flavor was the muffin? One word.', 'lemon', 'bran'),
        ('Repairs start Monday. The bridge reopens on {}. Which day can traffic resume? Day only.', 'Friday', 'Sunday'),
        ('The spare sheets are in the {}. Towels are in the basket. Where are the extra sheets? Just the noun.', 'drawer', 'closet'),
        ('The noon film is dubbed in {} with French subtitles. What language will I hear? One word.', 'Spanish', 'Italian'),
        ('Budget: 90 dollars. Actual bill: {} dollars. How much did we spend? Digits only.', '72', '85'),
        ('A fox crossed the track before a {} appeared. Which animal came second? One word.', 'deer', 'hare'),
        ('Pack a white shirt for practice and a {} one for the match. Game shirt color only, please.', 'blue', 'red'),
        ('The field trip goes to the {} instead of the zoo. Give the new destination in one word.', 'beach', 'museum'),
    ],
    'confirmation': [
        ('My ticket says row G, seat {}. What is my seat number? Omit the row.', '14', '21'),
        ('Wind is from the {}, blowing toward the hills. Which direction is it coming from? One word.', 'west', 'south'),
        ('Our pie uses pears for the filling and {} for the topping. Name just the topping.', 'cream', 'almonds'),
        ('The newsletter switched from weekly to {} issues. How often does it come out now? One word.', 'monthly', 'daily'),
        ('At the shelter the dog is called Pip and the cat is called {}. Give only the feline’s name.', 'Fig', 'Boots'),
        ('On the map, a star marks a well and a circle marks a {}. What does a circle stand for? Noun only.', 'spring', 'tower'),
        ('The walk is 12 miles by road or {} miles along the river. River distance in miles, just digits.', '7', '16'),
        ('We hired a pianist for dinner and a {} for brunch. Who plays the earlier meal? Job title only.', 'harpist', 'drummer'),
        ('The statue has a stone base but the figure itself is {}. Name the material above the base, one word.', 'bronze', 'wood'),
    ],
}

# Alternatives in this table are affirmative, then negative.
_BINARY = {
    'validation': [
        ('Review: The box was dented but the lamp itself is {}. Is the buyer happy with the lamp?', 'wonderful', 'awful'),
        ('Guests need a wristband. I {} mine. Do I have the required item?', 'brought', 'forgot'),
        ('I need a quiet room. The one upstairs is {}. Does it meet my need?', 'silent', 'noisy'),
        ('Last entry is at 5 pm. We arrive at {} pm. Are we in time?', '4', '6'),
        ('Only wool and silk require hand washing here. My scarf is {}. Must I wash it by hand?', 'silk', 'cotton'),
        ('The clerk said the fee was {} in my total. Does that total cover the fee?', 'included', 'not included'),
        ('Our guide walks {} us. Are we following the guide?', 'ahead of', 'behind'),
        ('The bakery opens every day except Tuesday. Today is {}. Is it open today?', 'Thursday', 'Tuesday'),
        ('The parcel arrived early. I would {} buy from this seller again. Would I return as a customer?', 'gladly', 'never'),
    ],
    'confirmation': [
        ('The hike was long. I {} every minute of it. Did I enjoy the hike?', 'loved', 'hated'),
        ('The lift takes at most six riders. There are {} of us. Can we all ride together?', 'six', 'seven'),
        ('All our mugs have handles. This cup {} a handle. Does it have the feature shared by our mugs?', 'has', 'lacks'),
        ('My train left {} the bell rang. Had it departed by the time of the bell?', 'before', 'after'),
        ('Feedback: Nice staff, but the soup was {}. Did the diner like the soup?', 'delicious', 'disgusting'),
        ('The pass covers both pools but not the gym. I want to use the {}. Am I covered?', 'indoor pool', 'gym'),
        ('I asked for plain rice. My bowl came {} sauce. Was there sauce on the rice?', 'with', 'without'),
        ('A green flag permits swimming and a black flag bans it. The flag is {}. May I swim?', 'green', 'black'),
        ('We needed two votes to pass. We got {}. Did the motion pass?', 'three', 'one'),
    ],
}

# Facts are ordered by whether they support, refute or leave open the claim.
_EVIDENCE = {
    'validation': [
        ('All express vans have radios. Van 8 {}. Claim: Van 8 has a radio.', 'is express', 'has no radio', 'is white'),
        ('No frozen meal is on sale. The stew {}. Claim: The stew is on sale.', 'is on sale', 'is frozen', 'is fresh'),
        ('The hall has a stage. The lobby {}. Claim: The lobby has a stage.', 'also has a stage', 'has no stage', 'has a sofa'),
        ('Every finalist gets a pin. The drummer {}. Claim: The drummer gets a pin.', 'is a finalist', 'gets no pin', 'entered the contest'),
        ('The east gate is locked. The west gate is {}. Claim: The west gate is locked.', 'locked too', 'unlocked', 'painted'),
        ('All garden plots are fenced. Plot 4 {}. Claim: Plot 4 is fenced.', 'is a garden plot', 'has no fence', 'is near a garden'),
        ('The bus ran late. The tram {}. Claim: The tram ran late.', 'ran late too', 'ran on time', 'carried ten people'),
        ('No glass jars are accepted. This jar {}. Claim: This jar is accepted.', 'is accepted', 'is glass', 'is plastic'),
        ('Every rental bike has lights. Bike 7 {}. Claim: Bike 7 has lights.', 'is a rental', 'lacks lights', 'has a bell'),
    ],
    'confirmation': [
        ('Members enter free. The chef {}. Statement: The chef enters free.', 'is a member', 'pays to enter', 'works nearby'),
        ('The main tent is dry inside. Inside the small tent it is {}. Statement: The small tent is dry inside.', 'dry', 'wet', 'dark'),
        ('Nothing in the attic is insured. The clock {}. Statement: The clock is insured.', 'is insured', 'is in the attic', 'is downstairs'),
        ('Every signed print is numbered. The owl print {}. Statement: The owl print is numbered.', 'is signed', 'is unnumbered', 'is unsigned'),
        ('My cousin owns a car. My uncle {}. Statement: My uncle owns a car.', 'owns one too', 'owns no car', 'drives to work'),
        ('No junior referee can vote. The referee in grey {}. Statement: That referee can vote.', 'can vote', 'is junior', 'is senior'),
        ('All attic windows face north. The round window {}. Statement: The round window faces north.', 'is an attic window', 'faces east', 'is shut'),
        ('The first flight landed safely. The second flight {}. Statement: The second flight landed.', 'landed early', 'never took off', 'had a new pilot'),
        ('Each prize rose has a ribbon. The yellow rose {}. Statement: The yellow rose has a ribbon.', 'won a prize', 'has no ribbon', 'smells sweet'),
    ],
}

_PEOPLE = {
    'validation': [
        ('Fern', 'Otis', 'Nell', 'camera', 'prints', 7, 4, 2),
        ('Basil', 'Ruth', 'Dale', 'canoe', 'paddles', 5, 8, 3),
        ('Iris', 'Glen', 'Vera', 'apron', 'eggs', 9, 6, 4),
        ('Tess', 'Hugo', 'Cleo', 'tent', 'pegs', 6, 7, 1),
        ('Evan', 'June', 'Saul', 'guitar', 'picks', 8, 3, 2),
        ('Faye', 'Leon', 'Bess', 'kite', 'ribbons', 4, 9, 3),
        ('Roy', 'Alma', 'Wade', 'toolbox', 'nails', 10, 5, 4),
        ('Mona', 'Jude', 'Gail', 'vase', 'roses', 3, 6, 2),
        ('Lars', 'Bea', 'Ross', 'album', 'stamps', 7, 8, 5),
    ],
    'confirmation': [
        ('Dora', 'Heath', 'Wren', 'easel', 'brushes', 6, 3, 2),
        ('Kirk', 'Elsa', 'Piers', 'chessboard', 'pawns', 7, 5, 3),
        ('Ruby', 'Grant', 'Lois', 'stove', 'logs', 8, 9, 4),
        ('Neil', 'Hope', 'Clark', 'basket', 'plums', 5, 7, 2),
        ('Lydia', 'Brock', 'Joan', 'violin', 'strings', 4, 6, 1),
        ('Reed', 'Mabel', 'Seth', 'press', 'sheets', 9, 8, 5),
        ('Edna', 'Miles', 'Kit', 'purse', 'coins', 10, 4, 3),
        ('Dean', 'Pearl', 'Ivan', 'sledge', 'blankets', 3, 5, 1),
        ('Polly', 'Felix', 'Joy', 'net', 'balls', 8, 6, 2),
    ],
}


def _stories(split):
    validation = split == 'validation'
    for text, a, b in _READING[split]:
        yield 'reading', text, ((a, a), (b, b))
    binary = ' Reply YES or NO only.' if validation else ' Give just YES or NO.'
    for text, yes, no in _BINARY[split]:
        yield 'yes_no', text + binary, ((yes, 'YES'), (no, 'NO'))
    labels = ('TRUE', 'FALSE', 'CANNOT TELL')
    instruction = (' Use only these facts. Answer TRUE, FALSE or CANNOT TELL.' if validation else
                   ' Based on this alone, write only TRUE, FALSE or CANNOT TELL.')
    for i, (text, *facts) in enumerate(_EVIDENCE[split]):
        yield 'evidence', text + instruction, [(f, labels[j]) for j, f in enumerate(facts) if j != i % 3]
    for i, (a, b, c, item, units, x, y, n) in enumerate(_PEOPLE[split]):
        if validation:
            story = [
                f'{a} owned a {item}. {b} bought it from {a}, then {{}} it to {c}.',
                f'{b} got a {item} from {a} as a gift. Later {b} {{}} it to {c}.',
                f'{c} wanted a {item}. {b} bought one from {a} and {{}} it to {c}.',
            ][i % 3]
            yield 'ownership', story + ' Who owns it now? Name only.', (('lent', b), ('sold', c))
            count = f'{a} has {x} {units} and {b} has {y}. {{}} gives {n} to {c}.'
            person = a if i % 2 else b
            sides = ((a, x - n), (b, x)) if person == a else ((a, y), (b, y - n))
            if i % 3 != 0:
                count = f'{b} starts with {y} {units}, {a} with {x}. {c} hands {{}} {n} more.'
                sides = ((a, x + n), (b, x)) if person == a else ((a, y), (b, y + n))
            question = f' How many does {person} have now? Number only.'
        else:
            story = [
                f'{a} borrowed a {item} from its owner {c}. After getting it back, {c} {{}}.',
                f'{b} repaired a {item} belonging to {c}. Then {c} {{}}.',
                f'{c} bought a {item} at auction. {a} admired it. The next day {c} {{}}.',
            ][i % 3]
            yield 'ownership', story + ' Whose property is it now? Just the name.', (
                (f'gave it to {b} for keeps', b), (f'let {b} use it for an hour', c))
            person, start = (a, x) if i % 2 else (b, y)
            count = f'At first {a} had {x} {units}, while {b} had {y}. {person} {{}} {n} {units}.'
            sides = (('lost', start - n), ('gained', start + n))
            if i % 3 == 1:
                count = f'{b} counted {y} {units} and {a} counted {x} of their own. {{}} got {n} more from {c}.'
                sides = ((a, x + n), (b, x)) if person == a else ((a, y), (b, y + n))
            question = f' Give the new count for {person} in digits.'
        yield 'arithmetic', count + question, sides


# Two parallel services per setting. Each row gives the selector, two lookup
# keys, and three independent readings: first service, second service, other key.
_DESKS = {
    'validation': [
        ('ferry', 'pier', 'sailing time', 'island', 'mainland', 'island_board', 'coast_board',
         'The {} boats leave from two piers. I need the sailing time at {key}. Time only.',
         [('Ash', 'Oak', '08:20', '09:45', '11:15'), ('Bay', 'Elm', '12:30', '13:50', '10:40'), ('Rock', 'Mill', '07:15', '06:45', '09:00')]),
        ('clinic', 'ward', 'bed count', 'adult', 'child', 'adult_beds', 'pediatric_census',
         'How many beds are in the {} unit of ward {key}? Just digits.',
         [('Birch', 'Pine', '14', '22', '16'), ('Lake', 'Brook', '17', '20', '13'), ('Hill', 'Park', '12', '18', '25')]),
        ('theater', 'play', 'ticket price', 'evening', 'matinee', 'night_rate', 'day_rate',
         'Quote the {} ticket price for {key} in dollars, without a currency sign.',
         [('Storm', 'Waves', '36', '20', '41'), ('Winter', 'Spring', '45', '28', '38'), ('Dust', 'Rain', '32', '19', '49')]),
    ],
    'confirmation': [
        ('warehouse', 'aisle', 'free space', 'cold', 'dry', 'chiller_space', 'dry_capacity',
         'In aisle {key}, what is the free space for {} storage? Cubic meters as a number.',
         [('K2', 'L4', '27', '61', '38'), ('P6', 'J1', '42', '19', '51'), ('V3', 'B8', '55', '32', '20')]),
        ('festival', 'stage', 'opening act', 'jazz', 'folk', 'jazz_opener', 'folk_lineup',
         'Stage {key} hosts two shows. Name only the opening act for the {} show.',
         [('Sun', 'Moon', 'Willow', 'Echo', 'Reef'), ('Mist', 'Cloud', 'Orbit', 'Tide', 'Flame'), ('Ice', 'Snow', 'Fable', 'Quartz', 'Rush')]),
        ('school', 'campus', 'room number', 'drawing', 'dance', 'art_room', 'dance_studio',
         'Which room should I go to for {} at the {key} campus? Return its number alone.',
         [('Harbor', 'Valley', '104', '211', '302'), ('Forest', 'Ridge', '312', '202', '106'), ('Garden', 'Creek', '207', '315', '110')]),
    ],
}


def _lookups(split, rng):
    for site, param, field, left, right, first, second, template, rows in _DESKS[split]:
        menu = [{'name': name, 'parameters': [param], 'description': f'Return the {field} for the {kind} service by {param} at this {site}.'}
                for name, kind in ((first, left), (second, right))]
        for i, (a, b, one, two, other) in enumerate(rows):
            rng.shuffle(menu)
            yield 'tool_choice', menu, [
                (template.format(kind, key=a), answer, (name, a))
                for kind, name, answer in ((left, first, one), (right, second, two))]
            kind, name, value = (left, first, one) if i != 1 else (right, second, two)
            if split == 'validation':
                rule = f'On weekdays use {a}; on weekends use {b}. Today is {{}}. '
                question = f'What is the {kind} {field} for the chosen {param}? Value only.'
                switches = ('Monday', 'Saturday')
                note = f'My {kind} list shows {field} for {{}}: {other}. '
                request = f'What is the {kind} {field} for {b}? Give only the value.'
            else:
                rule = f'Our team uses {b} in summer and {a} in winter. It is {{}}. '
                question = f'For our assigned {param}, give only the {field} for {kind}.'
                switches = ('winter', 'summer')
                note = f'Current notice for {{}} ({kind}): {field} = {other}. '
                request = f'I need the {field} at {b} for {kind}. Value alone, please.'
            yield 'tool_argument', menu, [
                (rule.format(season) + question, answer, (name, key))
                for season, key, answer in zip(switches, (a, b), (value, other))]
            # A notice about a different key cannot answer the request. Keep
            # the lookup key, value and menu fixed across this pair.
            distractor = rows[(i + 1) % len(rows)][1]
            yield 'tool_needed', menu, [(note.format(b) + request, other, None),
                                        (note.format(distractor) + request, other, (name, b))]


def cases(split: str) -> list[dict]:
    """Build a deterministic panel with two independently scored turns per pair."""
    if split not in ('validation', 'confirmation'):
        raise ValueError('Expected validation or confirmation')
    rng = Random(split)
    records = []

    def pair(category, menu, variants):
        pair_id = f'{split}.{category}.{len(records) // 2}'
        rng.shuffle(variants)
        for index, (prompt, answer, call) in enumerate(variants):
            messages = [{'role': 'user', 'content': prompt}]
            if call:
                name, key = call
                messages.append({'role': 'assistant', 'tool_call': {'name': name, 'arguments': [key]}})
                messages.append({'role': 'tool', 'content': answer})
            messages.append({'role': 'assistant', 'content': answer})
            records.append({'tools': list(menu), 'messages': messages, 'execution': {
                'schema_id': category, 'pair_id': pair_id, 'task_id': f'{pair_id}.{index}'}})

    for category, template, sides in _stories(split):
        pair(category, [], [(template.format(fact), str(answer), None) for fact, answer in sides])
    for category, menu, variants in _lookups(split, rng):
        pair(category, menu, variants)
    rng.shuffle(records)
    return records
