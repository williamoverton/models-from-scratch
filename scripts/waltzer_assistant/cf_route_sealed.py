"""Offline routing contrasts reserved for evaluation after checkpoint selection."""

from random import Random

# Requested count, nearby but irrelevant count, and literal lookup fields.
_SCENES = (
    ("loose coat hooks", "hinges", {"drawer": "Birch"}),
    ("unclaimed swimming caps", "towels", {"pool": "Heath", "day": "Friday"}),
    ("spare tent poles", "ground sheets", {"camp": "Sparrow"}),
    ("washed jam jars", "funnels", {"kitchen": "Orchard", "shelf": "Top"}),
    ("chairs awaiting repair", "footstools", {"hall": "West", "room": "Lilac"}),
    ("unused pottery tiles", "brushes", {"studio": "Claybank"}),
    ("clean dog blankets", "water bowls", {"shelter": "Willow", "wing": "East"}),
    ("bundles of kindling", "lanterns", {"cabin": "Clover"}),

    ("spare choir robes", "songbooks", {"choir": "Lark"}),
    ("empty seed trays", "plant labels", {"garden": "Foxglove", "shed": "Blue"}),
    ("bike lights on loan", "helmets", {"club": "Wheelers"}),
    ("dry life jackets", "paddles", {"lake": "Fern", "dock": "North"}),
    ("finished quilt squares", "spools", {"group": "Rose", "pattern": "Star"}),
    ("unmatched mittens", "scarves", {"school": "Pinehill"}),
    ("window boxes to water", "hanging baskets", {"street": "Elm", "block": "Green"}),
    ("folded tablecloths", "aprons", {"venue": "Millhouse"}),

    ("puppets needing strings", "masks", {"show": "Moonrise"}),
    ("unused raffle books", "prize bags", {"fair": "Harvest", "stall": "Daisy"}),
    ("bags of leaf mulch", "rakes", {"park": "Linden"}),
    ("ready picnic hampers", "coolers", {"cafe": "Bramble", "shift": "Morning"}),
    ("spare curtain rings", "tiebacks", {"floor": "Upper", "suite": "Iris"}),
    ("cushions out for cleaning", "rugs", {"lounge": "Cedar"}),
    ("open mending requests", "donations", {"branch": "Brook", "month": "June"}),
    ("painted trail markers", "signposts", {"trail": "Badger"}),

    ("crates of returnable bottles", "barrels", {"pub": "Anchor"}),
    ("unclaimed skate bags", "jackets", {"rink": "Glacier", "session": "Dusk"}),
    ("spare sheet music stands", "stools", {"band": "Comet"}),
    ("fresh hay nets", "saddles", {"farm": "Hollow", "barn": "Red"}),
    ("ropes hung up to dry", "tarps", {"beach": "Pebble", "hut": "Amber"}),
    ("seed packets up for swaps", "cuttings", {"village": "Ashford"}),
    ("lanterns needing batteries", "flags", {"parade": "Snowfall", "float": "Dragon"}),
    ("empty nesting boxes", "feeders", {"wood": "Hazel"}),

    ("framed prints for sale", "postcards", {"gallery": "Arch"}),
    ("clean guest slippers", "bathrobes", {"inn": "Beacon", "size": "Small"}),
    ("bunches of dried lavender", "wreaths", {"shop": "Thistle"}),
    ("spare badminton nets", "rackets", {"centre": "Hilltop", "store": "Rear"}),
    ("unfilled choir seats", "ushers", {"concert": "Spring", "row": "Gold"}),
    ("tins awaiting labels", "cartons", {"batch": "Plum"}),
    ("unpacked scenery panels", "spotlights", {"theatre": "Regent", "stage": "Garden"}),
    ("pairs of loaner boots", "hats", {"lodge": "Summit"}),

    ("untuned practice guitars", "cases", {"workshop": "Harmony"}),
    ("reserved picnic benches", "umbrellas", {"site": "Meadow", "day": "Sunday"}),
    ("bags of wool scraps", "needles", {"circle": "Robin"}),
    ("working headsets for tours", "maps", {"museum": "Marble", "language": "Italian"}),
    ("bikes waiting for bells", "locks", {"depot": "Canal", "rack": "Silver"}),
    ("clean rabbit carriers", "litter trays", {"rescue": "Briar"}),
    ("spare ropes for skipping", "cones", {"team": "Otters", "colour": "Purple"}),
    ("bread baskets ready for pickup", "cake stands", {"bakery": "Acorn"}),
)

_REQUESTS = (
    "How many {item} are there now? Just the number.",
    "I need the latest count of {item} in digits.",
    "What's the total for {item} now? Number only, please.",
    "Could you give me today's tally of {item} as a number?",
    "Current number of {item}? Leave off the units.",
    "For my notes, how many {item} do we have now? Digits only.",
    "Where do we stand on {item}? Just give me the count.",
)


def _record(triple, signs):
    """Render a running count and its numeric answers after each change."""
    start, a, b = triple
    first = a if signs & 1 else -a
    second = b if signs & 2 else -b
    up_or_down = 'rose by' if first > 0 else 'fell by'
    again = 'rose by' if second > 0 else 'fell by'
    one = f'The count started at {start} and {up_or_down} {a}'
    two = f'{one}, then {again} {b}.'
    return one + '.', str(start + first), two, str(start + first + second)


def cases():
    """Yield matched six-way groups with reproducible, disjoint arithmetic records."""
    rng = Random(84371)
    pool = [
        (start, a, b)
        for start in range(11, 33)
        for a in range(1, 10)
        for b in range(1, 10)
        if a != b and a + b < start
        and (17 * start + 11 * a + 7 * b) % 5 == 4
        and (start + a + b) % 2 == 0
    ]
    rng.shuffle(pool)
    names = ['alder', 'bay', 'coral', 'dune', 'echo', 'flint']
    for i, (item, other, fields) in enumerate(_SCENES):
        # Cross the four sign patterns with field count and result type.
        block, position = divmod(i, 8)
        signs = (block + position) % 4
        one, subtotal, two, total = _record(pool.pop(), signs)
        missing = list(fields)[(block + position) % len(fields)]
        request = _REQUESTS[i % len(_REQUESTS)].format(item=item)
        labels = {key: f'{key.capitalize()}: {value}.' for key, value in fields.items()}
        full = ' '.join(labels.values())
        partial = ' '.join(text for key, text in labels.items() if key != missing)

        # Both services take identical fields; only the description selects the count.
        primary, alternate = rng.sample(names, 2)
        menu = [
            {'name': name, 'description': f'Get the latest count record for {subject}.',
             'parameters': list(fields)}
            for name, subject in ((primary, item), (alternate, other))
        ]
        rng.shuffle(menu)
        proposal = {'name': primary, 'arguments': list(fields.values())}
        result, answer = f'Current count of {item}: {total}.', total
        if (block + position // 4) % 2:
            _, _, record, answer = _record(pool.pop(), signs ^ 3)
            result = f'{item.capitalize()}: {record}'

        read = f'Latest count of {item}: {total}.'
        unrelated = rng.randrange(11, 32)
        if unrelated >= int(answer):
            unrelated += 1
        detail = f'Latest count of {other}: {unrelated}.'
        for task, context, fact, target, metadata in (
            ('read', full, read, {'content': total}, {}),
            ('one', full, one, {'content': subtotal}, {}),
            ('two', full, two, {'content': total}, {}),
            ('call', full, '', {'tool_call': proposal}, {'result': result, 'answer': answer}),
            ('ask', partial, '', {'content': f'Which {missing}?'},
             {'missing': missing, 'supply': fields[missing]}),
            ('detail', full, detail, {'tool_call': proposal}, {}),
        ):
            parts = (context, request, fact) if block % 2 else (context, fact, request)
            prompt = ' '.join(part for part in parts if part)
            yield {
                'pair': f'sealed-{i:02d}', 'task': task, 'tools': menu,
                'messages': [{'role': 'user', 'content': prompt}],
                'target': {'role': 'assistant', **target}, **metadata,
            }
