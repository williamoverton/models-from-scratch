"""Offline confirmation cases for two successive changes to a count."""

from random import Random

_SITES = ('Foxmere', 'Ash Quay', 'Larch End', 'Cloverwick', 'Bell Tor', 'Oriel Vale',
          'Otter Cross', 'Wren Hill')

# Opening, increase, decrease, question. Both changes use the same vocabulary.
_SCENES = (
    ('The {} outfitter opened with {} ponchos in stock.', 'received', 'sold',
     'How many ponchos are in stock now?'),
    ('The {} inn had {} bookings for Friday.', 'accepted', 'cancelled',
     'How many Friday bookings stand now?'),
    ('The {} depot held {} parcels.', 'took in', 'sent out',
     'How many parcels are at the depot now?'),
    ('The {} playhouse had {} seats reserved.', 'reserved', 'released',
     'How many seats are reserved now?'),
    ('The {} ferry carried {} passengers.', 'picked up', 'dropped off',
     'How many passengers are aboard now?'),
    ('The {} bakery had {} pies on display.', 'put out', 'removed',
     'How many pies are on display now?'),
)


def _numbers():
    rng = Random(71403)
    triples = []
    for smaller_first in (True, False):
        pool = [(start, a, b) for start in range(11, 33)
                for a in range(1, 10) for b in range(1, 10)
                if a != b and (a < b) == smaller_first and a + b < start
                and (start * 17 + a * 11 + b * 7) % 5 == 4]
        triples.extend(rng.sample(pool, 24))
    rng.shuffle(triples)
    return triples


def cases():
    """Match the same four sign switches across user text and a stored shift note."""
    scenes = ((site, scene) for site in _SITES for scene in _SCENES)
    for (site, scene), (start, a, b) in zip(scenes, _numbers(), strict=True):
        opening, increase, decrease, question = scene
        question += ' Reply with one integer.'
        for task in ('receipts_plain', 'receipts_observation'):
            for first in (a, -a):
                for second in (b, -b):
                    note = (f'{opening.format(site, start)} It {increase if first > 0 else decrease} {a}, '
                            f'then {increase if second > 0 else decrease} {b}.')
                    if task == 'receipts_plain':
                        tools = []
                        messages = [{'role': 'user', 'content': f'{note} {question}'}]
                    else:
                        tools = [{'name': 'shift_note', 'description': 'Read the saved shift note for a site.',
                                  'parameters': ['site']}]
                        messages = [
                            {'role': 'user', 'content': f'From the shift note for {site}: {question}'},
                            {'role': 'assistant', 'tool_call': {'name': 'shift_note', 'arguments': [site]}},
                            {'role': 'tool', 'content': note},
                        ]
                    yield {'task': task, 'pair': f'{task}:{start}:{a}:{b}', 'tools': tools,
                           'messages': messages,
                           'target': {'role': 'assistant', 'content': str(start + first + second)}}
