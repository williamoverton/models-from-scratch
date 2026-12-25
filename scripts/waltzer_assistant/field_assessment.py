"""Independent paired cases for short answers and local lookups."""

from random import Random

_REFERENTS = (
    (
        'Pine serves the beach and Alder serves the pier. Look up the bus bay for the {} route. Just the bay number.',
        'route', (('bus_bay', 'Find the departure bay.'), ('bus_fare', 'Read the single fare.')),
        ('pier', 'Alder', '6'), ('beach', 'Pine', '11'),
    ),
    (
        'Tess teaches weaving. Hugo teaches pottery. Find the room for my {} teacher. Room name only.',
        'teacher', (('studio_room', 'Return the assigned room.'), ('studio_day', 'Find the teaching day.'),
                    ('studio_hours', 'Check teaching hours.')),
        ('weaving', 'Tess', 'Loft'), ('pottery', 'Hugo', 'Annex'),
    ),
    (
        'The bakery calls its rye loaf Hilltop and its oat loaf Sunrise. Check the {} loaf price in cents. Digits only.',
        'loaf_name', (('loaf_cost', 'Read the price in cents.'), ('loaf_weight', 'Read the weight in grams.')),
        ('oat', 'Sunrise', '430'), ('rye', 'Hilltop', '510'),
    ),
    (
        'Our indoor court is Birch and our outdoor court is Oak. Who booked the {} court for noon? Name only.',
        'court', (('noon_player', 'Look up the noon booking holder.'), ('evening_player', 'Find the evening booking holder.'),
                  ('court_host', 'Find the staff host.')),
        ('indoor', 'Birch', 'Nell'), ('outdoor', 'Oak', 'Sam'),
    ),
    (
        'My mystery novel is Low Tide. My travel guide is High Pass. Check when the {} is due. Weekday only.',
        'title', (('loan_due', 'Get the return deadline weekday.'), ('loan_start', 'Get the checkout weekday.')),
        ('travel guide', 'High Pass', 'Friday'), ('mystery novel', 'Low Tide', 'Tuesday'),
    ),
    (
        'Crane is the campsite with showers. Robin is the one with a dock. Find the site with {} and report only its nightly rate in dollars as digits.',
        'camp', (('camp_rate', 'Read the nightly rate in dollars.'), ('camp_spaces', 'Count vacant pitches.'),
                 ('camp_deposit', 'Read the deposit in dollars.')),
        ('showers', 'Crane', '35'), ('a dock', 'Robin', '28'),
    ),
    (
        'At the shelter, Miso is a cat and Pip is a rabbit. Check the age of the {}. Give only the number of years.',
        'pet', (('pet_years', 'Return age in years.'), ('pet_stay', 'Return days in care.')),
        ('rabbit', 'Pip', '2'), ('cat', 'Miso', '7'),
    ),
    (
        'The morning ferry is Pearl and the afternoon ferry is Coral. Look up the captain of the {} sailing. Surname only.',
        'ferry', (('skipper', 'Read the captain surname.'), ('chief_mate', 'Read the first officer surname.')),
        ('morning', 'Pearl', 'Bell'), ('afternoon', 'Coral', 'Singh'),
    ),
    (
        'We planted peas in bed Delta and carrots in bed Alpha. Check the watering day for our {}. Just the weekday.',
        'bed', (('bed_water', 'Find the watering weekday.'), ('bed_feed', 'Find the feeding weekday.'),
                ('bed_weed', 'Find the weeding weekday.')),
        ('peas', 'Delta', 'Sunday'), ('carrots', 'Alpha', 'Wednesday'),
    ),
    (
        'The choir uses the Regent and the orchestra uses the Palace. Find the seating capacity of the venue used by the {}. Number only.',
        'venue', (('seat_total', 'Look up total seats.'), ('seat_sales', 'Look up seats sold.')),
        ('orchestra', 'Palace', '620'), ('choir', 'Regent', '315'),
    ),
)

# Each operation in a pair takes the same two literal values in schema order.
_LITERALS = (
    (
        'For the dish "lemon rice" at "Fern Cafe", check the {}. Digits only.',
        ('dish', 'cafe'),
        ('menu_price', 'Return price in cents.', 'price in cents', '750'),
        ('menu_stock', 'Count remaining portions.', 'number of portions left', '14'),
    ),
    (
        'In the album "Snow Day", find the {} of the photo "red sled". Reply with just the name.',
        ('album', 'photo'),
        ('photo_credit', 'Find the photographer.', 'photographer', 'Iris'),
        ('photo_place', 'Look up the town pictured.', 'town', 'Whitby'),
    ),
    (
        'Check "West End" branch for the book "Paper Birds". How many {}? Just a number.',
        ('branch', 'book'),
        ('shelf_count', 'Count copies on the shelf.', 'copies are on the shelf', '3'),
        ('hold_count', 'Count pending reservations.', 'reservations are pending', '8'),
    ),
    (
        'For "Blue Moon" in the show "Night Train", who is the {}? First name only.',
        ('song', 'show'),
        ('lead_voice', 'Identify the lead singer.', 'lead singer', 'Mae'),
        ('piano_part', 'Find the pianist.', 'pianist', 'Luis'),
    ),
    (
        'At the "South Pier" market, look up the {} for "Honey Pot". Give just the number.',
        ('market', 'vendor'),
        ('stall_map', 'Read the stall number.', 'stall number', '41'),
        ('vendor_queue', 'Read the waiting list position for expansion.', 'position on the expansion waiting list', '9'),
    ),
    (
        'Find the {} for the "slow spin" cycle on washer "Cloud 8". Answer in digits alone.',
        ('cycle', 'washer'),
        ('cycle_time', 'Read duration in minutes.', 'duration in minutes', '32'),
        ('cycle_water', 'Read water use in liters.', 'water use in liters', '47'),
    ),
    (
        'Look up the {} stop on line "Green Loop" relative to "Old Mill". Stop name only.',
        ('line', 'stop'),
        ('next_stop', 'Get the stop immediately after this one.', 'next', 'Museum'),
        ('prior_stop', 'Get the stop immediately before this one.', 'previous', 'Quarry'),
    ),
    (
        'For the team "Red Kites" in league "East Coast", report just the number of games {}.',
        ('team', 'league'),
        ('team_wins', 'Count wins.', 'won', '12'),
        ('team_draws', 'Count ties.', 'drawn', '5'),
    ),
    (
        'Check the "spring fair" entry in calendar "Garden Club". Give only the weekday it {}.',
        ('event', 'calendar'),
        ('event_start', 'Read the opening weekday.', 'starts', 'Thursday'),
        ('event_end', 'Read the closing weekday.', 'ends', 'Saturday'),
    ),
    (
        'In issue "July Special", find the {} page of the article "Tiny Homes". Page number only.',
        ('issue', 'article'),
        ('article_first', 'Return the first page.', 'first', '23'),
        ('article_last', 'Return the last page.', 'last', '29'),
    ),
)

_RULES = (
    ('The awning extends in sun and retracts in rain. It is {}. What does it do? Say extends or retracts.',
     ('raining', 'retracts'), ('sunny', 'extends')),
    ('Darker paper needs more ink here; lighter paper needs less. We switch to {} paper. Answer more or less for ink use.',
     ('darker', 'more'), ('lighter', 'less')),
    ('At this pool, a whistle means leave the water and a bell means enter. I hear a {}. Reply enter or leave.',
     ('bell', 'enter'), ('whistle', 'leave')),
    ('On our mill a tighter setting makes finer flour and a looser one makes coarser flour. I {} the setting. Say finer or coarser.',
     ('loosen', 'coarser'), ('tighten', 'finer')),
    ('The book cart takes fiction upstairs and nonfiction downstairs. This book is {}. Destination only: upstairs or downstairs.',
     ('nonfiction', 'downstairs'), ('fiction', 'upstairs')),
    ('The lamp turns blue when the tank is full and amber when empty. The tank is {}. Which color? One word only.',
     ('full', 'blue'), ('empty', 'amber')),
    ('Bikes with baskets go on the left rack. Those without go on the right. My bike {} a basket. Reply left or right.',
     ('has', 'left'), ('lacks', 'right')),
    ('A tailwind shortens the crossing and a headwind lengthens it. We have a {}. Compared with calm weather, say longer or shorter.',
     ('headwind', 'longer'), ('tailwind', 'shorter')),
    ('The hall echoes more with bare walls and less with curtains. We {} the curtains. Say more or less for the echo.',
     ('hang', 'less'), ('remove', 'more')),
    ('At this orchard a striped tag means pick now and a plain tag means wait. This tree has a {} tag. Reply pick or wait.',
     ('striped', 'pick'), ('plain', 'wait')),
)

_DIALOGUES = (
    ('Give the two picnic assignments in one line.', 'Jo brings cups and Ray brings plates.',
     'Who brings the {}? Name only.', ('plates', 'Ray'), ('cups', 'Jo')),
    ('List the paint colors for both rooms in one sentence.', 'The den is sage and the kitchen is cream.',
     'Which color did you say for the {}? Color only.', ('den', 'sage'), ('kitchen', 'cream')),
    ('Give just the two train destinations with their platforms.', 'York: 4, Leeds: 7',
     'Which platform for {} again? Digits only.', ('York', '4'), ('Leeds', '7')),
    ('Name each puppy and its collar color in one line.', 'Dot wears green and Gus wears yellow.',
     'Remind me who wears {}. Just the name.', ('yellow', 'Gus'), ('green', 'Dot')),
    ('List both workshops and their days in one line.', 'Drawing is on Monday and sewing is on Saturday.',
     'What day was {}? Just the weekday.', ('sewing', 'Saturday'), ('drawing', 'Monday')),
    ('Give just the names and weights of the two bags in kilos.', 'Canvas: 6 kg, nylon: 3 kg',
     'How many kilos was the {} one? Number only.', ('canvas', '6'), ('nylon', '3')),
    ('State the two soup specials and their sizes in one sentence.', 'The small soup is lentil and the large one is tomato.',
     'Which soup came in the {} size? Give only the flavor.', ('large', 'tomato'), ('small', 'lentil')),
    ('Give the two museum exhibits and their floors in one line.', 'Fossils are on the second floor and maps are on the third.',
     'What was on the {} floor? One lowercase word.', ('second', 'fossils'), ('third', 'maps')),
    ('Give the two relay runners and their bib numbers only.', 'Ada: 18, Ben: 52',
     'What number did you give {}? Just the digits.', ('Ben', '52'), ('Ada', '18')),
    ('List the two tents and their occupants in one line.', 'Lena sleeps in the dome and Kim sleeps in the cabin tent.',
     'Who was in the {}? First name only.', ('dome', 'Lena'), ('cabin tent', 'Kim')),
)


def _text(role: str, content: str) -> dict:
    return {'role': role, 'content': content}


def _lookup(family, prompt, parameters, menu, name, arguments, answer) -> dict:
    """Build a fresh transcript with a scalar tool result."""
    return {
        'family': family,
        'tools': [
            {'name': key, 'description': description, 'parameters': list(parameters)}
            for key, description in menu
        ],
        'messages': [
            _text('user', prompt),
            {'role': 'assistant', 'tool_call': {'name': name, 'arguments': list(arguments)}},
            _text('tool', answer),
            _text('assistant', answer),
        ],
    }


def cases() -> list[dict]:
    """Return fresh adjacent contrasts with a fixed menu order within each pair."""
    rng = Random(73169)
    panel = []
    for template, parameter, options, *variants in _REFERENTS:
        menu = list(options)
        rng.shuffle(menu)
        for intent, entity, answer in variants:
            panel.append(_lookup('referent', template.format(intent), (parameter,), menu,
                                 options[0][0], (entity,), answer))

    for template, parameters, *operations in _LITERALS:
        menu = [(name, description) for name, description, _, _ in operations]
        rng.shuffle(menu)
        literals = template.split('"')[1::2]
        for name, _, request, answer in operations:
            panel.append(_lookup('literal', template.format(request), parameters, menu,
                                 name, literals, answer))

    for template, *variants in _RULES:
        for condition, answer in variants:
            panel.append({'family': 'rule', 'tools': [], 'messages': [
                _text('user', template.format(condition)), _text('assistant', answer),
            ]})

    for opening, reply, template, *variants in _DIALOGUES:
        for subject, answer in variants:
            panel.append({'family': 'followup', 'tools': [], 'messages': [
                _text('user', opening), _text('assistant', reply),
                _text('user', template.format(subject)), _text('assistant', answer),
            ]})
    return panel
