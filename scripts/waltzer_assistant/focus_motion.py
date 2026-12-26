"""Call story(i, initial=12, x=-3, y=1, varied=True) for prose and three questions."""

from random import Random

# Regular plurals only. Each phrase moves the stated quantity across the boundary.
_SCENES = (
    ('books', 'on the shelf', 'slid {} onto the shelf', 'pulled {} off the shelf'),
    ('coins', 'in the jar', 'dropped {} into the jar', 'shook {} out of the jar'),
    ('shirts', 'on the line', 'pegged {} onto the line', 'took {} down from the line'),
    ('plants', 'in the greenhouse', 'brought {} into the greenhouse', 'moved {} from the greenhouse to the patio'),
    ('mugs', 'in the cupboard', 'put {} away in the cupboard', 'got {} out of the cupboard'),
    ('tents', 'at the campsite', 'pitched {n} more {noun} at the campsite', 'packed up and hauled away {} from the campsite'),
    ('letters', 'in the mailbox', 'posted {} through the mailbox slot', 'collected {} from the mailbox'),
    ('crates', 'on the truck', 'loaded {} onto the truck', 'unloaded {} from the truck'),
    ('apples', 'in the basket', 'put {} straight into the basket', 'took {} from the basket for a pie'),
    ('posters', 'on the wall', 'taped {} to the wall', 'peeled {} off the wall'),
    ('chairs', 'in the hall', 'carried {} into the hall', 'carried {} out of the hall'),
    ('boats', 'at the dock', 'tied up {n} more {noun} at the dock', 'towed {} away from the dock'),
    ('candles', 'on the cake', 'stuck {} into the cake', 'plucked {} from the cake'),
    ('beads', 'on the string', 'threaded {} onto the string', 'slipped {} off the string'),
    ('towels', 'in the dryer', 'tossed {} into the dryer', 'pulled {} out of the dryer'),
    ('songs', 'on the playlist', 'put {n} more {noun} on the playlist', 'cut {} from the playlist'),
    ('photos', 'in the album', 'pasted {} into the album', 'lifted {} out of the album'),
    ('logs', 'in the shed', 'stacked {n} more {noun} in the shed', 'dragged {} out of the shed'),
    ('rugs', 'on the floor', 'spread {n} more {noun} on the floor', 'lifted {} off the floor'),
    ('cards', 'in the deck', 'shuffled {n} extra {noun} into the deck', 'dealt {} from the deck'),
    ('kites', 'in the air', 'launched {n} more {noun} into the air', 'reeled {} down to the ground'),
    ('bikes', 'on the rack', 'secured {n} more {noun} to the rack', 'lifted {} off the rack'),
    ('pencils', 'in the pouch', 'tucked {} into the pouch', 'fished {} out of the pouch'),
    ('parcels', 'in the van', 'stowed {} in the van', 'took {} out of the van for delivery'),
    ('seeds', 'in the bag', 'poured {} into the bag', 'tipped {} out of the bag'),
    ('eggs', 'in the nest', 'placed {} in the nest', 'gathered {} from the nest'),
    ('pins', 'on the map', 'pushed {} into the map', 'pulled {} out of the map'),
    ('balloons', 'on the fence', 'tied {} to the fence', 'took {} off the fence'),
    ('cookies', 'in the tin', 'packed {} into the tin', 'served {} from the tin'),
    ('names', 'on the guest list', 'wrote {n} more {noun} on the guest list', 'erased {} from the guest list'),
    ('files', 'in the folder', 'copied {n} new {noun} into the folder', 'deleted {} from the folder'),
    ('plates', 'on the table', 'set {n} more {noun} on the table', 'cleared {} from the table'),
    ('flags', 'on the roof', 'mounted {} on the roof', 'took {} down from the roof'),
    ('roses', 'in the vase', 'arranged {n} more {noun} in the vase', 'drew {} out of the vase'),
    ('rabbits', 'in the pen', 'guided {} into the pen', 'let {} out of the pen'),
    ('stones', 'in the pond', 'threw {} into the pond', 'scooped {} out of the pond'),
    ('bottles', 'in the cooler', 'put {n} more {noun} in the cooler', 'handed out {} from the cooler'),
    ('blankets', 'on the bed', 'laid {n} more {noun} on the bed', 'stripped {} off the bed'),
    ('models', 'in the display case', 'installed {} in the display case', 'lifted {} out of the display case'),
    ('stickers', 'on the notebook', 'stuck {} onto the notebook', 'scraped {} off the notebook'),
)

_NAMES = ('Lena', 'Omar', 'Jules', 'Kai', 'Grace', 'Milo', 'Nina', 'Theo', 'Ravi', 'Ivy')


def story(index: int, *, initial: int, x: int, y: int, varied: bool) -> tuple[str, tuple[str, str, str]]:
    """Describe two nonzero changes and ask for the starting, intermediate and final counts."""
    items, place, gain, loss = _SCENES[index % len(_SCENES)]
    first, second = Random(f'motion:actors:{index}').sample(_NAMES, 2)

    def event(change: int) -> str:
        """Render the action with a singular or plural object as needed."""
        n = abs(change)
        noun = items[:-1] if n == 1 else items
        if not varied:
            return f"{'added' if change > 0 else 'removed'} {n} {noun}"
        phrase = gain if change > 0 else loss
        return phrase.format(f'{n} {noun}', n=n, noun=noun)

    if not varied:
        text = f'There were {initial} {items} {place}. First {first} {event(x)}. Then {second} {event(y)}.'
        return text, (
            f'How many {items} were {place} at the start?',
            f'How many {items} were {place} after the first change?',
            f'How many {items} were {place} after both changes?',
        )

    pick = Random(f'motion:phrasing:{index}').choice
    count = f'{initial} {items} {place}'
    opening = pick((
        f'We started with {count}.',
        f'At first there were {count}.',
        f'I counted {count} before anyone got to work.',
        f'"I counted {count}," said {second}. "Let’s get started."',
        f'"There are {count}," said {first} before getting started.',
    ))
    a, b = f'{first} {event(x)}', f'{second} {event(y)}'
    actions = pick((
        f'{a}. A little later, {b}.',
        f'First {a}, then {b}.',
        f'{a} and afterwards {b}.',
        f'Once {a}, {b}.',
        f'{a}. After that, {b}.',
    ))
    start = pick((
        f'How many {items} were {place} to begin with?',
        f'Before {first} did anything, how many {items} were {place}?',
        f'What was the original count of {items} {place}?',
        f'Can you tell me how many {items} were {place} at first?',
    ))
    middle = pick((
        f'How many {items} were {place} just before {second} took over?',
        f'Right after {first} finished, how many {items} were {place}?',
        f'What was the count of {items} {place} between the changes?',
        f'How many {items} were {place} after {first}\'s turn but before {second}\'s?',
    ))
    end = pick((
        f'How many {items} were {place} once {second} finished?',
        f'What was the final count of {items} {place}?',
        f'In the end, how many {items} were {place}?',
        f'How many {items} are {place} now?',
    ))
    return f'{opening} {actions}', (start, middle, end)
