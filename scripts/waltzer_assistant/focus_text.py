"""Use group('train', i) or group('dev', i) for six questions about one passage."""

from random import Random

_ITEMS = ('lantern', 'kettle', 'puzzle', 'notebook', 'basket', 'mug', 'camera', 'blanket',
          'clock', 'backpack', 'scarf', 'radio', 'poster', 'lamp', 'mirror', 'chair')
_EVENTS = ('puppet show', 'chess lesson', 'film screening', 'dance class', 'book swap',
           'pottery workshop', 'choir rehearsal', 'jazz concert', 'cake sale', 'poetry reading')
_PLACES = ('Oak Hall', 'Blue Room', 'East Wing', 'Pine Lodge', 'West Court', 'Main Stage',
           'Lake House', 'Stone Barn', 'Maple Room', 'Hill House', 'Rose Hall', 'Sun Room')
_DEV_ITEMS = ('thermos', 'compass', 'hammock', 'tent', 'canoe', 'kayak', 'paddle', 'cooler')
_DEV_EVENTS = ('bird walk', 'boat tour', 'fishing clinic', 'trail run', 'kite contest', 'nature talk')
_DEV_PLACES = ('Windy Point', 'Reed Island', 'South Dock', 'Sandy Beach', 'Fox Cove', 'Fern Camp')


def _facts(rng, dev, schedule, names, codes):
    """Pair each subject with a distinct place and either a time or a catalogue code."""
    places = rng.sample(_DEV_PLACES if dev else _PLACES, 2)
    if schedule:
        slots = rng.sample(range(8 * 12, 21 * 12), 2)
        values = [f'{s // 12:02}:{s % 12 * 5:02}' for s in slots]
        sentence = rng.choice(('The {n} begins at {v} at {p}.', 'At {p}, the {n} starts at {v}.',
                               '{v} | {n} | {p}'))
        detail = rng.choice(('When does the {n} start?', 'What time is the {n}?'))
        check = rng.choice(('Does the {n} start at {v}?', 'Is {v} the time for the {n}?'))
        if dev:
            sentence = '{p} hosts the {n}, starting at {v}.'
            detail, check = 'When is the {n} due to begin?', 'Is the {n} scheduled for {v}?'
        task, kind, noun = 'time', 'time', 'event'
    else:
        values = codes
        sentence = rng.choice(('The {n} is on display at {p}. Its code is {v}.',
                               '{p} has the {n} (code {v}).', 'Exhibit {v}: {n} at {p}.'))
        detail = rng.choice(('What is the code for the {n}?', 'Which code marks the {n}?'))
        check = rng.choice(('Is {v} the code for the {n}?', 'Does the {n} have code {v}?'))
        if dev:
            sentence = 'The {n}, listed under code {v}, is available for hire at {p}.'
            detail, check = 'How is the {n} coded?', 'Is the {n} listed under {v}?'
        task, kind, noun = 'code', 'code', 'item'

    where = rng.choice(('Where is the {n}?', 'Which location is listed for the {n}?'))
    which = rng.choice(('Which {noun} is at {p}?', 'What {noun} is listed at {p}?'))
    if dev:
        where, which = 'What site is given for the {n}?', 'At {p}, which {noun} is mentioned?'
    reverse = rng.choice((True, False))
    correct = rng.randrange(2)
    lines, questions = [], []
    for i, name in enumerate(names):
        place, value = places[i], values[i]
        lines.append(sentence.format(n=name, p=place, v=value))
        location = (which.format(noun=noun, p=place), name) if reverse else (where.format(n=name), place)
        # Both checks propose the same value, so only the requested subject changes.
        questions.append([('named', *location, 'name'), (task, detail.format(n=name), value, kind),
                          ('binary', check.format(n=name, v=values[correct]),
                           'YES' if i == correct else 'NO', 'YES/NO')])
    return '\n'.join(lines), questions


def _reviews(rng, dev, names, codes):
    """Contrast two verdicts, sometimes with a concession pointing the other way."""
    praise = ('I loved the {n}.', 'The {n} was worth every penny.',
              'Despite the price, the {n} won me over.', 'The {n} exceeded my expectations.')
    criticism = ('I hated the {n}.', 'The {n} was a waste of money.',
                 'The {n} looked good, but overall it let me down.', 'I regret buying the {n}.')
    check = rng.choice(('Did the reviewer like the {n} overall?', 'Was the review of the {n} favorable?'))
    identify = rng.choice(('Which item got a {v} review?', 'What item drew a {v} reaction?'))
    detail = rng.choice(('What code goes with the {n}?', 'Which code identifies the {n}?'))
    line = rng.choice(('{v}: {text}', '{text} (Product code: {v})'))
    if dev:
        praise = ('I was delighted with the {n}.', 'The {n} had its quirks, but I adored it.')
        criticism = ('The {n} was a real disappointment.', 'Even at half price the {n} was a poor buy.')
        check = 'Was the writer happy with the {n} on balance?'
        identify, detail = 'Which piece of gear earned {v} feedback?', 'What is the gear code of the {n}?'
        line = 'Gear code {v} / Field notes: {text}'

    favorite = rng.randrange(2)
    lines, questions = [], []
    for i, name in enumerate(names):
        liked = i == favorite
        text = rng.choice(praise if liked else criticism).format(n=name)
        lines.append(line.format(v=codes[i], text=text))
        verdict = 'positive' if liked else 'negative'
        questions.append([('review', identify.format(v=verdict), name, 'name'),
                          ('code', detail.format(n=name), codes[i], 'code'),
                          ('binary', check.format(n=name), 'YES' if liked else 'NO', 'YES/NO')])
    return '\n'.join(lines), questions


def group(split, index):
    """Return paired questions at one, two and three user turns, alternating subjects."""
    if split not in ('train', 'dev'):
        raise ValueError('Expected train or dev')
    dev = split == 'dev'
    rng = Random(f'focus-text:{split}:{index}')
    topic = index % 3
    pool = (_DEV_EVENTS if dev else _EVENTS) if topic == 0 else (_DEV_ITEMS if dev else _ITEMS)
    names = rng.sample(pool, 2)
    letters = rng.sample('QXYZ' if dev else 'ABCDGHKLMNPR', 2)
    codes = [letter + str(rng.randrange(100, 10000)) for letter in letters]
    if topic == 2:
        passage, questions = _reviews(rng, dev, names, codes)
    else:
        passage, questions = _facts(rng, dev, topic == 0, names, codes)

    instruction = rng.choice(('Give only the exact {}.', 'Just the {}, please.', 'Reply with the {} only.'))
    binary = rng.choice(('Answer YES or NO.', 'YES/NO only.', 'Reply with YES or NO.'))
    if dev:
        instruction, binary = 'Copy the {} and nothing else.', 'Use only YES or NO.'

    # Keep history identical within each pair, varying which skill needs recall.
    order = rng.sample(range(3), 3)
    history, cases = [], []
    previous = rng.randrange(2)
    for depth, column in enumerate(order):
        for row in questions:
            task, question, answer, kind = row[column]
            suffix = binary if kind == 'YES/NO' else instruction.format(kind)
            prompt = f'{question} {suffix}'
            if not history:
                prompt = f'{passage}\n\n{prompt}'
            cases.append({'task': task, 'pair': f'text-{split}-{index}', 'tools': [],
                          'messages': [*history, {'role': 'user', 'content': prompt}],
                          'target': {'role': 'assistant', 'content': answer}})
        if depth < 2:
            branch = cases[-2 + previous]
            history = [*branch['messages'], branch['target']]
            previous = 1 - previous
    return cases
