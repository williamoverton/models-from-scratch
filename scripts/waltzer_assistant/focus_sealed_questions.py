"""Import cases() for a held-out question comprehension panel. Never train on these rows."""

from itertools import product
from random import Random


def _rows(pair, context, questions, mode, plan=None):
    """Keep the same conversation up to the question throughout each group."""
    for task, question, answer in questions:
        if mode == 0:
            messages = [{'role': 'user', 'content': f'{context}\n{question}'}]
        elif mode == 1:
            messages = [
                {'role': 'user', 'content': context},
                {'role': 'assistant', 'content': 'Got it.'},
                {'role': 'user', 'content': question},
            ]
        else:
            messages = [
                {'role': 'user', 'content': 'What is the plural of leaf?'},
                {'role': 'assistant', 'content': 'leaves'},
                {'role': 'user', 'content': f'{context}\n{question}'},
            ]
        row = {
            'task': task, 'pair': pair, 'tools': [], 'messages': messages,
            'target': {'role': 'assistant', 'content': str(answer)},
        }
        if task == 'final':
            row['plan'] = plan
        yield row


# Each setting gives two possible readings of one detail for a yes/no question.
# The questions refer to events rather than naming the operations to perform.
_SETTINGS = (
    (
        '{p} started a proof sheet with {n} photos. After adding {a} more, {p} cut {b} from the sheet. The shoot was at the {place}. {q} kept a separate sheet of {m} photos.',
        'How many photos did {p} put on the sheet to begin with?',
        'How many shots were on the sheet belonging to {p} just before the cut?',
        'How many photos made the finished sheet for {p}?',
        'What was the photo count on the sheet belonging to {q}?',
        'Was the shoot at the {guess}?', 'Where was the shoot? Omit the article.',
        ('pier', 'quarry', 'orchard', 'marina', 'vineyard', 'mill'), (1, -1),
    ),
    (
        'At {place}, {q} had {m} pottery tiles on display. {p} had {n} on a different stand, sold {a}, then unpacked {b} more for that stand.',
        'Before selling any, how many tiles did {p} have out?',
        'How many did {p} still have on display while the new tiles were packed away, after the sale?',
        'With the new tiles out, how many are on the stand run by {p}?',
        'How many tiles did {q} display?',
        'Is this a report from {guess}?', 'Give the market name.',
        ('Ash Market', 'Lime Market', 'Fern Market', 'Oak Market', 'Moss Market', 'Ivy Market'), (-1, 1),
    ),
    (
        'A field note from {p}: "I counted {n} seals on the rocks off {place}. Another {a} hauled out at noon and {b} more joined them at dusk." Over on the beach, {q} counted {m} seals.',
        'What was the first count by {p}?',
        'How many seals were on the rocks shortly after noon, before the dusk arrivals?',
        'After the dusk arrivals, how many seals were on the rocks?',
        'What number did {q} record for the beach?',
        'Did {guess} write the note about the rocks?', 'Name the site off which the rocks lie.',
        ('Gull Point', 'Cape Slate', 'Moon Bay', 'Long Head', 'Grey Cape', 'Otter Point'), (1, 1),
    ),
    (
        '{q} has a full spool of {m} metres of string. To rig the {place}, {p} took a different spool holding {n} metres and cut off {a} metres for the top and then {b} metres for the base.',
        'How many metres did {p} have on the spool before either cut?',
        'What length in metres was left on the spool used by {p} between cuts?',
        'Once both pieces are off, how many metres does {p} have left on that spool?',
        'How many metres of string does {q} have?',
        'Was {guess} the one cutting the string?', 'What was being rigged? Just the noun.',
        ('kite', 'puppet', 'banner', 'sail', 'tent', 'net'), (-1, -1),
    ),
    (
        'For the play {place}, {p} booked {n} seats, released {a} of them on Monday and booked {b} extra on Friday. A separate booking by {q} was for {m} seats.',
        'How many seats did {p} first reserve?',
        'What size was the booking for {p} on Wednesday?',
        'After the Friday change, how many seats were booked by {p}?',
        'How many seats were in the reservation made by {q}?',
        'Was the production called {guess}?', 'What is the title of the play?',
        ('Long Winter', 'Rust', 'Paper Crown', 'After Rain', 'Dry Land', 'Night Shift'), (-1, 1),
    ),
    (
        'Dispatch log, {place}: {p} checked in with {n} crates aboard, loaded {a} at the depot and dropped {b} at the lodge. In a second van, {q} carried {m} crates.',
        'How many crates were aboard when {p} checked in?',
        'How many crates did {p} drive from the depot to the lodge?',
        'What was the crate count for {p} on leaving the lodge?',
        'How many crates travelled with {q}?',
        'Was {guess} driving the second van?', 'Which route does the log cover? Give its full name.',
        ('Pine Route', 'Lake Route', 'Peak Route', 'Ridge Route', 'Hill Route', 'Coast Route'), (1, -1),
    ),
)

_NAMES = (
    'Bryn', 'Faye', 'Len', 'Otis', 'Dora', 'Zane', 'Iris', 'Nell', 'Gus',
    'Cleo', 'Roy', 'Kit', 'Ruth', 'Hugo', 'Edna', 'Oren', 'Lina', 'Milo',
)


def _numbers():
    """Draw distinct magnitudes from the reserved partition before assigning signs."""
    triples = [
        (n, a, b) for n, a, b in product(range(11, 33), range(1, 10), range(1, 10))
        if a != b and a + b < n and (17*n + 11*a + 7*b) % 5 == 4 and (n + a + b) % 2 == 0
    ]
    rng = Random(8392)
    rng.shuffle(triples)
    for setting, frame in enumerate(_SETTINGS):
        story, first, middle, last, other, binary, extract, places, signs = frame
        for j, place in enumerate(places):
            i = 6 * setting + j
            n, a, b = triples.pop()
            x, y = signs[0] * a, signs[1] * b
            p, q = rng.sample(_NAMES, 2)
            m = rng.choice([k for k in range(10, 35) if k not in (n, n+x, n+x+y, a, b)])
            correct, wrong = place, places[(j + 1) % len(places)]
            if setting in (2, 3):
                correct, wrong = p, q
            elif setting == 5:
                correct, wrong = q, p
            yes = (j + setting) % 2 == 0
            fields = {'p': p, 'q': q, 'n': n, 'a': a, 'b': b, 'm': m, 'place': place,
                      'guess': correct if yes else wrong}
            questions = (
                ('initial', first.format(**fields), n),
                ('intermediate', middle.format(**fields), n+x),
                ('final', last.format(**fields), n+x+y),
                ('other', other.format(**fields), m),
                ('binary', binary.format(**fields) + ' YES or NO.', 'YES' if yes else 'NO'),
                ('extract', extract, place),
            )
            context = story.format(**fields) + ' Give only the answer, using digits for counts and lengths.'
            yield from _rows(f'qs-num-{i}', context, questions, j % 3, f'{n}{x:+}={n+x};{n+x}{y:+}')


# Each passage is paired with four spans and two claims, one true and one false.
_TEXT = (
    (
        'I tried the {a} and the {b} on the towpath. The {a} rode beautifully but the saddle pinched. The {b} rattled over every bump, yet its brakes were superb.',
        ('ride', 'Which bike rode beautifully?', 'a'), ('noise', 'Which bike rattled?', 'b'),
        ('fault', 'What pinched?', 'saddle'), ('praise', 'Which parts were superb?', 'brakes'),
        'Did the reviewer like the brakes on the {b}?', 'Was it the {a} that rattled over every bump?',
        (('Plover', 'Jet'), ('Comet', 'Finch'), ('Kestrel', 'Swift')),
    ),
    (
        'I would order the {a} again for the crust alone. The {b} arrived cold, though the filling was lovely. Both pies came with peas.',
        ('repeat', 'Which pie would the writer order again?', 'a'), ('cold', 'Which pie came cold?', 'b'),
        ('feature', 'What stood out about the {a}?', 'crust'), ('side', 'What came with both pies?', 'peas'),
        'Was the filling of the {b} well received?', 'Did only the {a} come with peas?',
        (('steak pie', 'onion pie'), ('bean pie', 'chicken pie'), ('fish pie', 'mushroom pie')),
    ),
    (
        'At {b} the score drowned out the dialogue. At {a} I could hear every word but the seats were dreadful. Both cinemas had spotless floors.',
        ('sound', 'Where was the dialogue clear?', 'a'), ('mix', 'Where was the score too loud?', 'b'),
        ('comfort', 'What was dreadful at {a}?', 'seats'), ('cleanliness', 'What was spotless?', 'floors'),
        'Was the music a problem at {b}?', 'Did the writer praise the seats at {a}?',
        (('Arcade', 'Regent'), ('Beacon', 'Rialto'), ('Palace', 'Forum')),
    ),
    (
        'The ferry {a} has a steel hull and a wooden deck. Its sister ship {b} has an aluminium hull and a steel deck.',
        ('hull', 'What is the hull of {b} made of?', 'aluminium'), ('deck', 'What material forms the deck of {b}?', 'steel'),
        ('vessel', 'Which ferry has a wooden deck?', 'a'), ('sister', 'Name the sister ship of {a}.', 'b'),
        'Is the hull of {a} steel?', 'Does {b} have a wooden deck?',
        (('Wild Rose', 'Lark'), ('Tern', 'Morning Star'), ('Sea Mist', 'Cormorant')),
    ),
    (
        'The archive keeps the original map of {a} in a drawer. A copy hangs in the hallway. The map of {b} on the stairs is an original.',
        ('storage', 'Where is the original of {a}?', 'drawer'), ('display', 'Where is the copy?', 'hallway'),
        ('stairs', 'Which town is on the stairs map?', 'b'), ('copy', 'Which town appears in the hallway?', 'a'),
        'Is the stairs map an original?', 'Is the original of {a} hanging in the hallway?',
        (('Dunford', 'Wick'), ('Hartwell', 'Benton'), ('Elmswick', 'Low Fell')),
    ),
    (
        'On the record sleeve, {b} is credited with flute on Dawn and drums on Dusk. {a} plays bass on Dawn and sings on Dusk.',
        ('instrument', 'What does {b} play on Dawn?', 'flute'), ('percussion', 'Who plays drums?', 'b'),
        ('voice', 'Who sings on Dusk?', 'a'), ('track', 'On which track does {a} play bass?', 'Dawn'),
        'Does {b} play drums on Dusk?', 'Is {a} credited with flute on Dawn?',
        (('Sage', 'Rowan'), ('Pip', 'Greta'), ('Drew', 'Alma')),
    ),
    (
        '{a}: "I can bring a hammer. Can you bring the nails?"\n{b}: "Sure. Shall we meet at the shed?"\n{a}: "Better make it the barn."\n{b}: "Barn it is."',
        ('offer', 'Who offered the hammer?', 'a'), ('supply', 'What did {b} agree to bring?', 'nails'),
        ('proposal', 'Which meeting spot was suggested first?', 'shed'), ('agreement', 'Where will they meet?', 'barn'),
        'Did {b} suggest the shed?', 'Did {a} agree to meet at the shed?',
        (('Vera', 'Bea'), ('Ari', 'Dale'), ('Jo', 'Nico')),
    ),
    (
        '{b}: "My scarf is green. Have you seen it?"\n{a}: "There is a blue one on the bench."\n{b}: "Found mine! It was under the chair."',
        ('owner', 'Who lost track of a scarf?', 'b'), ('colour', 'What colour was the scarf on the bench?', 'blue'),
        ('finder', 'Who mentioned the bench first?', 'a'), ('location', 'Under what was the green scarf found?', 'chair'),
        'Was the lost scarf green?', 'Was the scarf that {b} wanted on the bench?',
        (('Kel', 'Jill'), ('Mavis', 'Bo'), ('Lin', 'Orla')),
    ),
    (
        '{a}: "Did the printer send the posters?"\n{b}: "Only the flyers. The posters go out tomorrow."\n{a}: "Fine, I will put the flyers in the lobby now."',
        ('delivery', 'What has the printer sent?', 'flyers'), ('pending', 'What still needs to go out?', 'posters'),
        ('speaker', 'Who said when the posters would go out?', 'b'), ('volunteer', 'Who will put things in the lobby?', 'a'),
        'Are the posters due to go out tomorrow?', 'Have the posters already been sent?',
        (('Evan', 'Rae'), ('Floyd', 'Fran'), ('Sid', 'Iona')),
    ),
    (
        'Revised rota: {a} opens the studio on Tuesday and closes it on Sunday. {b} opens on Sunday and closes on Tuesday. Ignore the old rota.',
        ('opener', 'Who opens on Tuesday?', 'a'), ('closer', 'Who closes on Tuesday?', 'b'),
        ('opening_day', 'Which day does {b} open?', 'Sunday'), ('closing_day', 'Which day does {b} close?', 'Tuesday'),
        'Is {a} down to close on Sunday?', 'Does {a} open on Sunday?',
        (('Otto', 'Lou'), ('Ina', 'Bess'), ('Teo', 'Wren')),
    ),
    (
        'Festival change: {b} moves from Friday to Monday, still at the chapel. {a} stays on Friday but moves from the chapel to the square.',
        ('new_day', 'When is {b} now?', 'Monday'), ('venue', 'Where will {a} take place?', 'square'),
        ('moved', 'Which act changed days?', 'b'), ('stayed', 'Which act kept its day?', 'a'),
        'Is {b} still at the chapel?', 'Will {a} perform on Monday?',
        (('Violet Hour', 'North Wind'), ('White Noise', 'Spare Keys'), ('High Tide', 'Driftwood')),
    ),
    (
        'For the morning tour of {a}, board at gate C at 09:15. The afternoon tour of {b} leaves from gate F at 14:30. Both return to gate A.',
        ('time', 'Give the departure time for {b} as HH:MM.', '14:30'), ('gate', 'Which gate for boarding the {a} tour? Letter only.', 'C'),
        ('return', 'Give the return gate letter for {b}.', 'A'), ('destination', 'Which site is toured in the morning?', 'a'),
        'Does the {b} tour leave from gate F?', 'Does the {a} tour return to gate C?',
        (('Bell Tower', 'Stone Fort'), ('Cedar Hall', 'Glass House'), ('West Cave', 'Old Wharf')),
    ),
)


def _passages():
    """Vary subjects within each passage and alternate the order of the claims."""
    for section, (story, *items, true, false, subjects) in enumerate(_TEXT):
        for j, (a, b) in enumerate(subjects):
            i = 3 * section + j
            names = {'a': a, 'b': b}
            questions = [
                (task, question.format(**names), names.get(answer, answer))
                for task, question, answer in items
            ]
            claims = [(true, 'YES'), (false, 'NO')]
            if i % 2:
                claims.reverse()
            for task, (claim, answer) in zip(('check', 'verify'), claims):
                questions.append((task, claim.format(**names) + ' YES or NO.', answer))
            context = story.format(**names) + '\nReply with just the requested words, without articles or explanation.'
            yield from _rows(f'qs-text-{i}', context, questions, (section + j) % 3)


def cases():
    """Yield six questions per shared context, with no tool menu."""
    yield from _numbers()
    yield from _passages()
