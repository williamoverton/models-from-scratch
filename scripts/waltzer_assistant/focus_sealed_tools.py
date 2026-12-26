"""Independent evaluation only. Iterate cases() for six matched views per request."""

from random import Random

# Identifiers run from broad to specific. A shorter selection requests the
# published specification for that scope, not an unspecified individual item.
# Each measure has a display label, a spoken question and six possible readings.
_SETTINGS = (
    ('weaving', ('mill', 'loom', 'pattern'), (
        ('warp colour', 'What colour are the lengthwise threads?', 'rust lilac ivory indigo plum olive'),
        ('weft colour', 'What colour runs across the fabric?', 'teal ochre navy coral beige tan'),
        ('cloth width in cm', 'How wide is the cloth in centimetres?', '80 92 105 116 140 152'),
        ('threads per inch', 'How many threads are there per inch?', '60 75 90 110 120 160'),
    )),
    ('bowling', ('alley', 'lane', 'session'), (
        ('ball weight in pounds', 'How many pounds does the house ball weigh?', '8 9 10 11 12 14'),
        ('shoe colour', 'What colour are the rental shoes?', 'green red purple yellow blue black'),
        ('warmup minutes', 'How many minutes are allowed for practice?', '3 5 7 9 12 15'),
        ('players per team', 'How many bowlers make up a team?', '2 3 4 5 6 8'),
    )),
    ('bookbinding', ('bindery', 'series', 'volume'), (
        ('spine material', 'What is the spine made of?', 'leather linen cotton paper silk vinyl'),
        ('endpaper colour', 'What shade are the endpapers?', 'cream mint gold maroon grey peach'),
        ('page height in mm', 'How tall is a page in millimetres?', '188 200 235 248 273 310'),
        ('pages per section', 'How many pages form one sewn section?', '8 12 16 20 24 32'),
    )),
    ('planetarium', ('dome', 'show', 'edition'), (
        ('opening planet', 'Which planet appears first?', 'Mars Venus Jupiter Neptune Saturn Mercury'),
        ('closing planet', 'Which planet do we see last?', 'Earth Saturn Uranus Venus Neptune Jupiter'),
        ('running time in minutes', 'How many minutes does the presentation last?', '22 35 40 48 54 65'),
        ('narration language', 'What language is the commentary in?', 'English Polish Arabic Welsh Greek German'),
    )),
    ('tile making', ('works', 'range', 'design'), (
        ('surface finish', 'What finish does the face have?', 'gloss matte satin textured polished rustic'),
        ('edge shape', 'What shape is the rim?', 'rounded square tapered curved scalloped stepped'),
        ('tile thickness in mm', 'How thick is each tile in millimetres?', '5 7 8 10 12 16'),
        ('tiles per box', 'How many tiles come in a carton?', '6 9 15 20 25 36'),
    )),
    ('rowing', ('regatta', 'race', 'heat'), (
        ('course length in metres', 'How many metres will the crews row?', '250 500 750 1000 1500 2000'),
        ('lane count', 'How many lanes are in use?', '2 3 4 5 6 8'),
        ('start flag colour', 'What colour flag marks the start?', 'white green orange pink yellow blue'),
        ('finish flag colour', 'What colour flag marks the finish?', 'red purple black navy lime brown'),
    )),
    ('paper recycling', ('plant', 'line', 'batch'), (
        ('incoming paper grade', 'What grade of paper goes in?', 'newsprint kraft tissue glossy mixed coated'),
        ('output colour', 'What colour is the recycled sheet?', 'buff sand pearl white grey straw'),
        ('sheets per bundle', 'How many sheets are wrapped together?', '50 100 125 150 200 250'),
        ('bundles per pallet', 'How many bundles fit on a pallet?', '12 18 24 32 40 48'),
    )),
    ('puppet theatre', ('troupe', 'production', 'act'), (
        ('backdrop location', 'What place is painted on the backdrop?', 'castle forest beach market village meadow'),
        ('opening prop', 'Which prop appears first?', 'basket lantern broom crown mirror kettle'),
        ('puppet count', 'How many puppets appear on stage?', '3 4 6 7 9 11'),
        ('curtain colour', 'What colour is the curtain?', 'scarlet pink gold jade violet silver'),
    )),
    ('candle making', ('workshop', 'collection', 'blend'), (
        ('main scent', 'Which fragrance is strongest?', 'lemon pine vanilla cinnamon rose lavender'),
        ('wick material', 'What is the wick made of?', 'cotton wood hemp linen bamboo paper'),
        ('burn time in hours', 'How many hours should a candle last?', '14 18 24 30 36 42'),
        ('wax weight in grams', 'How many grams of wax go into each candle?', '95 120 165 210 250 300'),
    )),
    ('miniature golf', ('park', 'course', 'hole'), (
        ('obstacle theme', 'What is the obstacle modelled after?', 'windmill bridge rocket train lighthouse tunnel'),
        ('ball colour', 'Which colour ball is issued?', 'lime violet orange pink silver white'),
        ('stroke limit', 'How many strokes are allowed before moving on?', '5 6 7 8 9 10'),
        ('marker shape', 'What shape is the tee marker?', 'star circle diamond arrow triangle square'),
    )),
    ('kite building', ('maker', 'model', 'version'), (
        ('sail material', 'What fabric is the sail made from?', 'nylon silk cotton polyester linen rayon'),
        ('frame material', 'What are the spars made of?', 'bamboo pine carbon aluminium spruce fibreglass'),
        ('tail length in cm', 'How long is the tail in centimetres?', '50 75 90 120 180 220'),
        ('wing span in cm', 'How far apart are the wing tips in centimetres?', '68 88 100 135 160 190'),
    )),
    ('chocolate packing', ('factory', 'assortment', 'pack'), (
        ('wrapper colour', 'What colour is the foil wrapper?', 'purple copper silver pink green yellow'),
        ('box shape', 'What shape is the gift box?', 'oval square round rectangular hexagonal triangular'),
        ('pieces per layer', 'How many chocolates are in each layer?', '4 6 8 9 12 16'),
        ('layers per box', 'How many layers are stacked in a box?', '1 2 3 4 5 6'),
    )),
)


def _request(domain, question, keys, values, style, fact=''):
    """Render only the identifiers the user has actually supplied."""
    references = [f'{key} {values[key]}' for key in keys]
    if len(references) > 1:
        references = [', '.join(references[:-1]) + ' and ' + references[-1]]
    scope = f' for {references[0]}' if references else ''
    intro = (
        f'I need the {domain} specification{scope}.',
        f'About the {domain} listing{scope}:',
        f'I have a {domain} question{scope}.',
    )[style]
    instruction = (
        'Give just the value without units.',
        'Reply with the word or number alone.',
        'Just the answer, no label or units.',
    )[style]
    note = f' My copy says {fact}.' if fact else ''
    return {'role': 'user', 'content': f'{intro}{note} {question} {instruction}'}


def _group(index, domain, fields, measures, arity):
    """Keep the same binding and service response across all evidence conditions."""
    pair = f'ss-{index}'
    rng = Random(pair)
    keys = list(fields[:arity])
    values = {key: f'{rng.choice("ABCDEFGHJKLMNPRSTUVW")}{n}'
              for key, n in zip(keys, rng.sample(range(11, 100), arity))}
    mentions = rng.sample(keys, arity)
    missing = rng.choice(keys)
    style = rng.randrange(3)
    width = 2 + (index // 3 + arity) % 3
    # Rotate the requested property independently of menu position.
    wanted = (index + index // 6) % 4
    others = rng.sample([i for i in range(4) if i != wanted], 3)
    short = others[0] if rng.randrange(2) else None
    tools = []
    for i in [wanted, *others]:
        scope = keys[:1] if i == short else keys
        tools.append({
            'name': f'{rng.choice(("vex", "oru", "nim", "pax", "zul"))}_{100 + 4 * index + i}',
            'description': f'Read the {domain} {measures[i][0]}.',
            'parameters': rng.sample(scope, len(scope)),
        })
    selected = tools[0]
    menu = tools[:width]
    rng.shuffle(menu)
    alternatives = tools[1:]
    rng.shuffle(alternatives)

    label, question, readings = measures[wanted]
    answer = rng.choice(readings.split())
    observation = f'{label}: {answer}'
    nearby, _, other_readings = measures[others[1]]
    detail = f'{nearby}: {rng.choice(other_readings.split())}'
    call = {'role': 'assistant', 'tool_call': {
        'name': selected['name'], 'arguments': [values[k] for k in selected['parameters']],
    }}
    reply = {'role': 'assistant', 'content': answer}
    request = _request(domain, question, mentions, values, style)
    partial = _request(domain, question, [k for k in mentions if k != missing], values, style)
    known = _request(domain, question, mentions, values, style, observation)
    incidental = _request(domain, question, mentions, values, style, detail)
    fallback = {**request, 'content': request['content'] + ' If you cannot obtain it, answer UNAVAILABLE.'}

    common = {'pair': pair, 'tools': menu}
    yield {**common, 'task': 'call', 'messages': [request], 'target': call,
           'result': observation, 'answer': answer}
    yield {**common, 'task': 'ask', 'messages': [partial], 'missing': missing,
           'supply': values[missing], 'target': {'role': 'assistant', 'content': f'Which {missing}?'}}
    yield {**common, 'task': 'known', 'messages': [known], 'target': reply}
    yield {**common, 'task': 'detail', 'messages': [incidental], 'target': call}
    yield {'pair': pair, 'tools': alternatives[:width], 'task': 'unavailable', 'messages': [fallback],
           'target': {'role': 'assistant', 'content': 'UNAVAILABLE'}}
    yield {**common, 'task': 'result', 'target': reply,
           'messages': [request, call, {'role': 'tool', 'content': observation}]}


def cases():
    """Yield 72 groups of six, with two requests per arity in each setting."""
    for setting, (domain, fields, measures) in enumerate(_SETTINGS):
        for offset in range(6):
            yield from _group(6 * setting + offset, domain, fields, measures, 1 + offset % 3)
