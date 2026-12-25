"""Training conversations for copying literal passages into client-side text tools."""

import random
import re

_SINGLE = {
    'uppercase': ('Convert text to uppercase.', ('Make it all caps.', 'Convert to uppercase.'), str.upper),
    'lowercase': ('Convert text to lowercase.', ('Use all lowercase.', 'Make every letter lowercase.'), str.lower),
    'reverse_lines': (
        'Reverse line order without editing the lines.',
        ('Reverse the order of the lines.', 'List the lines from bottom to top.'),
        lambda s: '\n'.join(reversed(s.split('\n'))),
    ),
    'first_word': (
        'Extract the first word without punctuation.',
        ('Give me the opening word, no punctuation.', 'Extract the first word without punctuation.'),
        lambda s: re.findall(r'[A-Za-z]+', s)[0],
    ),
    'last_word': (
        'Extract the last word without punctuation.',
        ('Give me the final word, no punctuation.', 'Extract the last word without punctuation.'),
        lambda s: re.findall(r'[A-Za-z]+', s)[-1],
    ),
}

_WITH_CHAR = {
    'count_char': (
        'Count exact occurrences of a character, matching case.',
        ('Count occurrences of "{}". Match case.', 'How many times does "{}" appear, case sensitive?'),
        lambda s, c: str(s.count(c)),
    ),
    'count_folded': (
        'Count a character ignoring case.',
        ('Count "{}" in either case.', 'How many times does "{}" occur? Ignore case.'),
        lambda s, c: str(s.lower().count(c.lower())),
    ),
    'mask_char': (
        'Replace each exact match of a character with a single asterisk.',
        ('Mask every "{}" with * (case sensitive).', 'Replace each exact "{}" with an asterisk.'),
        lambda s, c: s.replace(c, '*'),
    ),
    'has_char': (
        'Return yes or no for whether the character appears, matching case.',
        ('Is "{}" present? Match case. Answer yes or no.', 'Does it contain "{}" exactly? Yes or no.'),
        lambda s, c: 'yes' if c in s else 'no',
    ),
}


def _notes(rng):
    """Use different texts for each pair, preserving repeated whitespace and punctuation."""
    place = rng.choice(('the lake', 'the old mill', 'Maple Hill', 'the pier', 'the footbridge', 'the dunes'))
    time = rng.choice(('at dawn', 'after lunch', 'before sunset', 'on Friday', 'at noon', 'in April'))
    outing = rng.choice(('A walk', 'Picnic', 'Birds', 'First snow', 'Sketching', 'Tea', 'Clouds'))
    item = rng.choice(('rain boots', 'warm socks', 'sun hats', 'water bottles', 'extra towels', 'maps'))
    food = rng.choice(('Pear tart', 'Iced tea', 'Lemon cake', 'Hot soup', 'Fresh bread', 'Apple slices'))
    return rng.sample((
        f'{outing} near {place} {time}',
        f'{outing} by {place}\nBring {item}!',
        f'Packing list:\n{item}\nSnacks for two',
        f'Wait, wait!  Did we pack the {item}?',
        f'{food} for two, please.  No rush.',
        f'{food.upper()}\nVery very good!',
        f'Plan A: {outing.lower()} by {place}\nPlan B: {food.lower()} at home',
        f'Next stop:  {place}\nBack {time}.',
        f'{food} again? Yes, yes, YES!',
        f'Remember the {item}.\nReally,  remember the {item}.',
        f'{outing.upper()} / {place.title()} / {time.title()}',
        f'Lunch {time}: soup,  salad and tea.',
    ), 4)


def _menu(rng, operations):
    """Include plausible same-arity alternatives with different parameter and alias orderings."""
    keys = rng.sample(list(operations), rng.randint(2, 4))
    aliases = rng.sample(('elm', 'coral', 'finch', 'mint', 'oak', 'pebble', 'lily', 'fern'), len(keys))
    tools = {}
    for key, alias in zip(keys, aliases):
        fields = [rng.choice(('text', 'passage', 'source', 'note', 'body'))]
        if operations is _WITH_CHAR:
            fields.insert(rng.randrange(2), rng.choice(('character', 'char', 'symbol')))
        tools[key] = {
            'name': rng.choice((f'note_{key}', f'text_{key}', alias, f'client_{alias}')),
            'description': operations[key][0],
            'parameters': fields,
        }
    return tools


def group(index: int) -> list[dict]:
    """Pair two actions on one note, then switch the note for the same action."""
    rng = random.Random(f'literal:{index}')
    notes = _notes(rng)
    cases = []
    for operations, (left, right) in ((_SINGLE, notes[:2]), (_WITH_CHAR, notes[2:])):
        tools = _menu(rng, operations)
        first, second = rng.sample(list(tools), 2)
        if 'reverse_lines' in (first, second):
            left, right = (s if '\n' in s else s.replace(' ', '\n', 1) for s in (left, right))
        char = ''
        if operations is _WITH_CHAR:
            letters = [c for c in left if c.isalpha()]
            char = rng.choice(letters) if rng.randrange(4) else rng.choice('aeiouZ,!?')
        requests = {k: rng.choice(operations[k][1]).format(char) for k in (first, second)}
        intro = rng.choice(('Use a browser tool.', 'Use the client text tools.', 'Use a text tool.', ''))
        closing = rng.choice(('Just the result.', 'Return only the output.', 'No commentary.'))
        frame = rng.choice(('"{}"', '“{}”', '```\n{}\n```', 'Note:\n{}', 'Passage:\n{}'))
        alternatives = rng.choice((True, False))
        before = rng.choice((True, False))
        for key, text in ((first, left), (second, left), (second, right)):
            request = requests[key]
            if alternatives:
                source = f'A: "{left}"\nB: "{right}"'
                request = f'Use only passage {"A" if text == left else "B"}. {request}'
            else:
                source = frame.format(text)
            instruction = ' '.join(part for part in (intro, request, closing) if part)
            prompt = '\n\n'.join((instruction, source) if before else (source, instruction))
            tool = tools[key]
            args = [char if p in ('character', 'char', 'symbol') else text for p in tool['parameters']]
            result = operations[key][2](text, char) if char else operations[key][2](text)
            cases.append({
                'tools': list(tools.values()),
                'messages': [
                    {'role': 'user', 'content': prompt},
                    {'role': 'assistant', 'tool_call': {'name': tool['name'], 'arguments': args}},
                    {'role': 'tool', 'content': result},
                    {'role': 'assistant', 'content': result},
                ],
                'execution': {'schema_id': f'literal_{index}_{len(args)}', 'task_id': f'literal_{key}'},
            })
    rng.shuffle(cases)
    return cases
