"""Development contrasts that reverse a transfer while keeping the question fixed."""

import random

import focus_panel


def cases():
    """Yield four direct count questions in each direction for 96 story pairs."""
    rng = random.Random(73281)
    names = ['Bella', 'Ellis', 'Fraser', 'Kira', 'Mina', 'Ruth', 'Gabe', 'Lia']
    for index, (start, first, second) in enumerate(rng.sample(focus_panel.triples('dev'), 96)):
        owner, other = rng.sample(names, 2)
        item, singular = rng.choice((('cherries', 'cherry'), ('beads', 'bead'),
                                     ('pins', 'pin'), ('magnets', 'magnet')))
        transfer_first = index % 2 == 0
        gain = index % 4 < 2
        amount, change = (first, second) if transfer_first else (second, first)
        delta = change if gain else -change

        # Keep the partner's counts distinct from the owner's in both versions.
        counts = {start, start + delta, first, second}
        for shift in (amount, -amount):
            counts.update((start + shift, start + delta + shift))
        partner = rng.choice([n for n in range(10, 33)
                              if counts.isdisjoint((n, n - amount, n + amount))])
        holdings = [f'{owner} had {start} {item}', f'{other} had {partner} {item}']
        rng.shuffle(holdings)
        intro = rng.choice(('At the outset', 'To begin with', 'At the start'))
        opening = f'{intro}, {holdings[0]} and {holdings[1]}.'
        action = rng.choice(('found', 'bought') if gain else ('lost', 'threw away'))
        independent = f'{owner} {action} {change} {singular if change == 1 else item}.'
        moved = f'{amount} {singular if amount == 1 else item}'
        verb = rng.choice(('gave', 'handed', 'passed'))
        sequence = rng.choice((('First', 'Next'), ('First', 'Then')))
        before = rng.choice(('at the start', 'before either event'))
        between = rng.choice(('right after the first event', 'just before the second event'))
        end = rng.choice(('after both events', 'at the end'))

        for direction, donor, recipient, shift in (('in', other, owner, amount),
                                                   ('out', owner, other, -amount)):
            transfer = f'{donor} {verb} {moved} to {recipient}.'
            one, two = (transfer, independent) if transfer_first else (independent, transfer)
            story = f'{opening} {sequence[0]}, {one} {sequence[1]}, {two}'
            middle = start + (shift if transfer_first else delta)
            for task, person, when, answer in (
                ('opening', owner, before, start),
                ('middle', owner, between, middle),
                ('ending', owner, end, start + delta + shift),
                ('other', other, end, partner - shift),
            ):
                prompt = f'{story} How many {item} did {person} have {when}?'
                yield {'pair': f'dir-{index}', 'task': f'{task}_{direction}', 'tools': [],
                       'messages': [{'role': 'user', 'content': prompt}],
                       'target': {'role': 'assistant', 'content': str(answer)}}
