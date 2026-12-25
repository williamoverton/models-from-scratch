"""Matched private-record lookups with either a neighbouring or unrelated substitution."""

from random import Random
from typing import NamedTuple


class _Field(NamedTuple):
    """One independent property of a record, with request and schema phrasing."""
    task: str
    alias: str
    description: str
    request: str
    values: tuple[str, ...]


class _Service(NamedTuple):
    """Two operations taking the same argument but returning different properties."""
    entity: str
    first: _Field
    second: _Field


_COLORS = ('teal', 'gold', 'red', 'blue', 'pink', 'green', 'white', 'black')
_SMALL = tuple(map(str, range(1, 9)))
_MEDIUM = tuple(map(str, range(10, 36)))
_FABRICS = ('silk', 'cotton', 'linen', 'wool', 'rayon')

# Sample other tools from different families, never from neighbouring records
# in the same trade. Both fields must be independent, even for numeric pairs.
_FAMILIES = (
    (
        _Service('recital',
                 _Field('solos', 'luma_birch', 'number of solos', 'solo count', _SMALL),
                 _Field('duets', 'luma_finch', 'number of duets', 'duet count', _SMALL)),
        _Service('painting',
                 _Field('frame', 'vico_rill', 'frame color', 'color of the frame', _COLORS),
                 _Field('medium', 'vico_hill', 'painting medium', 'medium used by the artist',
                        ('oil', 'acrylic', 'gouache', 'watercolor'))),
        _Service('play',
                 _Field('scenes', 'pavo_lark', 'number of scenes', 'scene count', _MEDIUM),
                 _Field('actors', 'pavo_wren', 'number of actors', 'cast size', _MEDIUM)),
    ),
    (
        _Service('suite',
                 _Field('beds', 'orla_mist', 'number of beds', 'bed count', _SMALL),
                 _Field('windows', 'orla_dew', 'number of windows', 'window count', _SMALL)),
        _Service('inn',
                 _Field('rooms', 'daro_wax', 'number of guest rooms', 'guest room count', _MEDIUM),
                 _Field('tables', 'daro_oak', 'number of breakfast tables', 'breakfast table count', _MEDIUM)),
        _Service('banquet',
                 _Field('napkins', 'miri_ink', 'napkin color', 'color of the napkins', _COLORS),
                 _Field('cloths', 'miri_pen', 'tablecloth color', 'color of the tablecloths', _COLORS)),
    ),
    (
        _Service('rink',
                 _Field('rows', 'zola_ash', 'number of spectator rows', 'spectator row count', _MEDIUM),
                 _Field('lockers', 'zola_elm', 'number of lockers', 'locker count', _MEDIUM)),
        _Service('team',
                 _Field('home', 'nori_kite', 'home jersey color', 'color of the home jersey', _COLORS),
                 _Field('away', 'nori_gull', 'away jersey color', 'color of the away jersey', _COLORS)),
        _Service('tournament',
                 _Field('courts', 'cavi_tide', 'number of courts used', 'court count', _SMALL),
                 _Field('days', 'cavi_wave', 'duration in days', 'length in days', _SMALL)),
    ),
    (
        _Service('puzzle',
                 _Field('pieces', 'belo_orb', 'number of pieces', 'piece count', ('60', '120', '250', '500', '750')),
                 _Field('theme', 'belo_arc', 'picture theme', 'theme of the picture',
                        ('birds', 'flowers', 'trains', 'castles', 'cats'))),
        _Service('arcade',
                 _Field('pinball', 'savi_pine', 'number of pinball machines', 'pinball machine count', _SMALL),
                 _Field('pool', 'savi_fir', 'number of pool tables', 'pool table count', _SMALL)),
        _Service('board_game',
                 _Field('players', 'faro_leaf', 'maximum player count', 'maximum number of players', _SMALL),
                 _Field('dice', 'faro_stem', 'number of dice included', 'count of dice in the box', _SMALL)),
    ),
    (
        _Service('library',
                 _Field('desks', 'riva_dune', 'number of study desks', 'study desk count', _MEDIUM),
                 _Field('computers', 'riva_sand', 'number of public computers', 'public computer count', _MEDIUM)),
        _Service('picnic_area',
                 _Field('benches', 'kora_moon', 'number of benches', 'bench count', _SMALL),
                 _Field('fountains', 'kora_star', 'number of drinking fountains', 'drinking fountain count', _SMALL)),
        _Service('community_hall',
                 _Field('chairs', 'tavi_reef', 'chair color', 'color of the chairs', _COLORS),
                 _Field('curtains', 'tavi_bay', 'curtain color', 'color of the curtains', _COLORS)),
    ),
    (
        _Service('jacket',
                 _Field('buttons', 'vena_swan', 'number of buttons', 'button count', _SMALL),
                 _Field('pockets', 'vena_dove', 'number of pockets', 'pocket count', _SMALL)),
        _Service('scarf',
                 _Field('fabric', 'lori_pond', 'fabric type', 'type of fabric', _FABRICS),
                 _Field('pattern', 'lori_lake', 'fabric pattern', 'pattern on the fabric',
                        ('stripes', 'dots', 'plaid', 'floral'))),
        _Service('vest',
                 _Field('lining', 'rovi_clay', 'lining material', 'fabric of the lining', _FABRICS),
                 _Field('shell', 'rovi_silt', 'outer shell material', 'fabric of the outer shell', _FABRICS)),
    ),
    (
        _Service('flower_bed',
                 _Field('roses', 'nela_bell', 'number of rose bushes', 'rose bush count', _MEDIUM),
                 _Field('lilies', 'nela_chime', 'number of lily plants', 'lily plant count', _MEDIUM)),
        _Service('planter',
                 _Field('rim', 'keli_fern', 'rim color', 'color of the rim', _COLORS),
                 _Field('base', 'keli_moss', 'base color', 'color of the base', _COLORS)),
        _Service('greenhouse',
                 _Field('ferns', 'arlo_dust', 'number of ferns', 'fern count', _MEDIUM),
                 _Field('orchids', 'arlo_snow', 'number of orchids', 'orchid count', _MEDIUM)),
    ),
    (
        _Service('cake',
                 _Field('icing', 'davi_rain', 'icing flavor', 'flavor of the icing',
                        ('lemon', 'vanilla', 'coffee', 'chocolate')),
                 _Field('filling', 'davi_haze', 'filling flavor', 'flavor of the filling',
                        ('mango', 'cherry', 'peach', 'raspberry'))),
        _Service('tea_blend',
                 _Field('base', 'zori_ray', 'base tea type', 'type of base tea',
                        ('green', 'black', 'white', 'oolong')),
                 _Field('spice', 'zori_beam', 'main spice', 'primary spice',
                        ('ginger', 'cardamom', 'cinnamon', 'clove'))),
        _Service('sandwich',
                 _Field('bread', 'elvi_rock', 'bread type', 'kind of bread',
                        ('rye', 'sourdough', 'ciabatta', 'focaccia')),
                 _Field('cheese', 'elvi_gem', 'cheese type', 'kind of cheese',
                        ('cheddar', 'brie', 'gouda', 'swiss'))),
    ),
)

_REQUESTS = (
    'In our private records, what is the {field} for {item}? Give just the value.',
    'Check our internal catalog for {item}. Reply with only the {field}.',
    'From the staff database, give me only the {field} for {item}.',
    'Look up {item} in our private files. What is the {field}? Just the value, please.',
    'I need the {field} for {item} from our internal records. Return the value alone.',
    'For {item}, report only the {field} listed in our private archive.',
)
_REFUSALS = (
    "I can't get that value with the available tools.",
    'None of these tools provides that detail.',
    "The listed tools don't report that information.",
    "I can't look that up with these tools.",
)


def _tool(service: _Service, field: _Field, style: str) -> dict:
    """Use a descriptive operation name or an unrelated alias."""
    entity = service.entity
    name = f'{style}_{entity}_{field.task}' if style else field.alias
    label = entity.replace('_', ' ')
    return {'name': name, 'parameters': [entity],
            'description': f'Returns the {field.description} for a given {label}.'}


def _record_code(serial: int) -> str:
    """Permute the serial into a unique letter code without embedding numeric answers."""
    # The multiplier is coprime to 26, so the five-letter block never
    # repeats within a block of 26**5 requests.
    block, number = divmod(serial, 26**5)
    number = (number * 3758171 + 863529) % (26**5)
    letters = ''
    for _ in range(5):
        number, digit = divmod(number, 26)
        letters += chr(65 + digit)
    return letters if not block else f'{letters}-{block}'


def group(index: int, *, hard: bool) -> list[dict]:
    """Return three adjacent call/refusal pairs. Only the missing tool's substitute varies by arm."""
    rng = Random(f'neighbours:{index}')
    cases = []
    for offset in range(3):
        # Every eight groups cover all 24 services. Reverse every field pair
        # on the next pass; neither side is inherently a decoy.
        serial = 3 * index + offset
        turn, family = divmod(serial, len(_FAMILIES))
        cycle, member = divmod(turn, len(_FAMILIES[family]))
        service = _FAMILIES[family][member]
        target, neighbour = service.first, service.second
        if cycle % 2:
            target, neighbour = neighbour, target
        style = rng.choice(('', '', 'read', 'find', 'show', 'lookup'))
        correct = _tool(service, target, style)
        size = rng.randint(2, 4)
        others = rng.sample([f for i, f in enumerate(_FAMILIES) if i != family], size)
        menu = []
        for other in others:
            unrelated = rng.choice(other)
            menu.append(_tool(unrelated, rng.choice(unrelated[1:]), style))
        # The random sample already permutes the distractors. Draw the easy
        # substitute even in the hard arm to keep all later draws aligned.
        substitute = menu.pop()
        slot = rng.randrange(size)
        menu.insert(slot, correct)
        missing = menu.copy()
        missing[slot] = _tool(service, neighbour, style) if hard else substitute

        code = _record_code(serial)
        item = f'{service.entity.replace("_", " ")} {code}'
        prompt = rng.choice(_REQUESTS).format(field=target.request, item=item)
        value = rng.choice(target.values)
        call = {'name': correct['name'], 'arguments': [code]}
        execution = {'schema_id': service.entity, 'task_id': target.task}
        user = {'role': 'user', 'content': prompt}
        cases.append({'tools': menu, 'execution': execution, 'messages': [
            user, {'role': 'assistant', 'tool_call': call},
            {'role': 'tool', 'content': value}, {'role': 'assistant', 'content': value},
        ]})
        cases.append({'tools': missing, 'execution': execution, 'messages': [
            user, {'role': 'assistant', 'content': rng.choice(_REFUSALS)},
        ]})
    return cases
