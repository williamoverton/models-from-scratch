"""Call group twice with the same inputs and opposite natural flags for matched lessons."""

from random import Random
from typing import NamedTuple


class Scene(NamedTuple):
    """Describe a location, its changing count and a separate fixed count."""

    place: str
    name: str
    units: str
    other: str
    opening: str
    gain: str
    loss: str


_TRAIN = (
    Scene('bakery', 'Hearth', 'rolls', 'pies', 'The first batch at {site} yielded {start} rolls.',
          'the baker put out {n} more', 'a customer bought {n}'),
    Scene('marina', 'Heron', 'boats', 'canoe racks', 'Overnight, {start} boats lay moored at {site}.',
          'another {n} came in', '{n} left for open water'),
    Scene('library', 'Willow', 'atlases', 'globes', 'On opening day {site} had {start} atlases on the shelf.',
          'a clerk shelved {n} more', 'readers checked out {n}'),
    Scene('theater', 'Orchid', 'empty seats', 'aisles', 'Before the rush there were {start} empty seats at {site}.',
          'cancellations freed up {n} seats', 'the ushers filled {n} seats'),
    Scene('orchard', 'Foxglove', 'apple trees', 'pear trees', 'A winter survey at {site} counted {start} apple trees.',
          'the crew planted {n} more', 'the crew cut down {n}'),
    Scene('gallery', 'Copper', 'prints', 'statues', 'For its opening show, {site} displayed {start} prints.',
          'the curator hung {n} more', 'the curator took {n} down'),
    Scene('garage', 'Axle', 'vans', 'trailers', 'The morning shift found {start} vans parked at {site}.',
          'drivers parked another {n}', 'drivers took {n} out on deliveries'),
    Scene('cafe', 'Juniper', 'clean mugs', 'spoons', 'At breakfast time {site} had {start} clean mugs ready.',
          'the dishwasher supplied {n} more', 'the staff used {n} for coffee'),
    Scene('workshop', 'Anvil', 'hinges', 'bolts', 'The stock sheet for {site} opened with {start} hinges.',
          'a supplier dropped off {n} more', 'a fitter used {n} on doors'),
    Scene('pond', 'Pebble', 'ducks', 'lilies', 'At dawn a watcher spotted {start} ducks on the water at {site}.',
          '{n} more landed', '{n} flew away'),
    Scene('station', 'Junction', 'bikes', 'benches', 'At sunrise {start} bikes stood in the racks at {site}.',
          'riders returned {n}', 'commuters rented {n}'),
    Scene('school', 'Sycamore', 'desks', 'bookcases', 'At the beginning of term {site} had {start} desks.',
          'the district sent over {n} more', 'the caretaker scrapped {n}'),
    Scene('camp', 'Pioneer', 'tents', 'fire pits', 'The first count of tents at {site} came to {start}.',
          'scouts pitched {n} more', 'scouts packed up {n}'),
    Scene('studio', 'Clay', 'bowls', 'vases', 'The display window at {site} started out with {start} bowls.',
          'the potter added {n}', 'the potter removed {n}'),
    Scene('market', 'Clover', 'melons', 'pumpkins', 'When trading began, {site} had {start} melons for sale.',
          'a farmer brought in {n} more', 'shoppers took home {n}'),
    Scene('arena', 'Summit', 'skaters', 'coaches', 'For warmups {start} skaters were on the ice at {site}.',
          '{n} more joined in', '{n} stepped off the ice'),
)

_DEV = (
    Scene('quarry', 'Slate', 'trucks', 'cranes', 'At daybreak the queue at {site} held {start} trucks.',
          '{n} more pulled into line', '{n} drove out of the queue'),
    Scene('mill', 'Brook', 'sacks', 'barrels', 'An early inventory listed {start} sacks at {site}.',
          'workers unloaded another {n} into storage', 'workers shipped {n} away'),
    Scene('museum', 'Quartz', 'fossils', 'gems', 'The original exhibit at {site} featured {start} fossils.',
          'a donor contributed {n} more to the exhibit', 'staff withdrew {n} for study'),
    Scene('farm', 'Bramble', 'goats', 'hens', 'Last spring the herd at {site} numbered {start} goats.',
          'the farmer acquired {n} more', 'the farmer sold {n}'),
)


def _story(scene, start, x, y, other, natural, rng):
    """Keep events chronological while moving the unrelated fact around the account."""
    site = f'{scene.name} {scene.place}'
    if not natural:
        events = [f"{'Added' if d > 0 else 'Removed'} {abs(d)} {scene.units}." for d in (x, y)]
        return (f'{site} started with {start} {scene.units}. First: {events[0]} Then: {events[1]} '
                f'There were also {other} {scene.other}.')

    opening = scene.opening.format(site=site, start=start)
    first, second = [(scene.gain if d > 0 else scene.loss).format(n=abs(d)) for d in (x, y)]
    aside = rng.choice((f'There were also {other} {scene.other} at {site}.',
                        f'The count of {scene.other} stayed at {other}.',
                        f'A separate tally shows {other} {scene.other}.'))
    events = rng.choice((f'First {first}, then {second}.', f'Early on, {first}. Later, {second}.',
                         f'{first.capitalize()}. After that, {second}.',
                         f'Before long {first}, and a while later {second}.'))
    return rng.choice((f'{aside} {opening} {events}', f'{opening} {events} {aside}',
                       f'{opening} As for {scene.units}, {events[0].lower()}{events[1:]} {aside}'))


def _questions(scene, relation, natural, dev, rng):
    """Choose independent requests for the six views of a single account."""
    u, o, p = scene.units, scene.other, scene.place
    if not natural:
        return (f'How many {u} were there initially?',
                f'How many {u} were there after the first change only?',
                f'How many {u} were there after both changes?',
                f'How many {o} were there?',
                f'Were there {relation} {u} than {o} initially? YES or NO.',
                f'What is the name of the {p}? Name only, without the word {p}.')
    if dev:
        choices = (
            (f'What was the original figure for {u}?', f'How many {u} did we begin with?'),
            (f'How many {u} would a recount just before the second event show?',
             f'Where did the tally of {u} stand between events?'),
            (f'What does that leave us with in {u}?', f'How many {u} are there as of the last update?'),
            (f'Can you pick out the figure for {o}?', f'What quantity of {o} was reported?'),
            (f'At the outset, did we have {relation} {u} than {o}?',
             f'Is it true that there were {relation} {u} than {o} to begin with?'),
            (f'Which word gives the {p} its name?', f'What single word identifies the {p}?'))
        cues = ('', ' Use YES or NO.', ' Omit the type of location.')
    else:
        choices = (
            (f'How many {u} were there before anything happened?', f'What did the count of {u} start at?',
             f'Go back to the beginning. How many {u} were there?', f'Give me the opening tally for {u}.'),
            (f'Stop after the first event. How many {u} are there at that point?',
             f'Just before the last change, how many {u} were there?',
             f'What was the count of {u} right after the first update?',
             f'Ignore the second change for now. How many {u} does the first one leave?'),
            (f'How many {u} are there now?', f'After all that, how many {u} are left?',
             f'What is the closing count for {u}?', f'Include both changes. How many {u} do you get?'),
            (f'What about the {o}? How many were there?', f'How many {o} does the account mention?',
             f'I only need the count of {o}. What was it?', f'How many {o} were at the {p}?'),
            (f'Did the {p} start with {relation} {u} than {o}?',
             f'Were there {relation} {u} than {o} before the first change?',
             f'Looking only at the opening counts, were there {relation} {u} than {o}?'),
            (f'What is the one-word name of the {p}?', f'Which name comes right before the word {p}?',
             f'Fill in the missing name: ___ {p}.'))
        cues = ('', ' Answer YES or NO.', ' Just the name.')
    number, binary, name = cues
    return tuple(rng.choice(options) + rng.choice(('', cue))
                 for options, cue in zip(choices, (number, number, number, number, binary, name), strict=True))


def group(split, index, numbers, *, natural: bool):
    """Return six matched questions, with identical labels across language treatments."""
    start, a, b = numbers
    scenes = {'train': _TRAIN, 'dev': _DEV}[split]
    scene = scenes[index % len(scenes)]
    rng = Random(f'language:{split}:{index}')
    x, y = rng.choice((a, -a)), rng.choice((b, -b))
    # Keep the comparison independent of both movements and avoid accidental answer matches.
    excluded = {start, a, b, start + x, start + x + y}
    other = rng.randint(2, 2 * start + 1)
    while other in excluded:
        other = rng.randint(2, 2 * start + 1)
    # Alternate within pairs and reverse polarity on each pass through the scenes.
    more = (start > other) == ((index + index // len(scenes)) % 2 == 0)
    relation = 'more' if more else 'fewer'
    answer = 'YES' if (start > other if more else start < other) else 'NO'
    # Draw the numerical contract before varying the prose, independently of the requested quantity.
    contract = rng.choice(('', '', ' Just the number.', ' Reply in digits.', ' Give only the count.'))
    story = _story(scene, start, x, y, other, natural, rng)
    questions = _questions(scene, relation, natural, split == 'dev', rng)

    # Prior turns identify the changing category, never its quantity or the site name.
    tools, history = [], []
    if index % 5 == 2:
        tools = [{'name': 'read_notes', 'description': 'Read the shift notes for a weekday.',
                  'parameters': ['weekday']}]
        history = [{'role': 'assistant', 'tool_call': {'name': 'read_notes', 'arguments': ['Monday']}},
                   {'role': 'tool', 'content': story}]
    elif index % 5 in (0, 1):
        ask = 'Which items changed in number?' if not natural else 'What are we tracking through both changes?'
        history = [{'role': 'user', 'content': f'{story} {ask}'},
                   {'role': 'assistant', 'content': scene.units}]

    cases = []
    tasks = ('initial', 'intermediate', 'final', 'other', 'binary', 'extract')
    values = (start, start + x, start + x + y, other, answer, scene.name)
    for task, question, value in zip(tasks, questions, values, strict=True):
        if task not in ('binary', 'extract'):
            question += contract
        if tools:
            messages = [{'role': 'user', 'content': f'Read the shift notes for Monday. {question}'}, *history]
        else:
            prompt = question if history else f'{story} {question}'
            messages = [*history, {'role': 'user', 'content': prompt}]
        case = {'task': task, 'pair': f'lang-{split}-{index}', 'tools': tools,
                'messages': messages, 'target': {'role': 'assistant', 'content': str(value)}}
        if task == 'final':
            case['plan'] = f'{start}{x:+}={start+x};{start+x}{y:+}'
        cases.append(case)
    return cases
