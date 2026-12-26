"""Six independent requests about the same transfer, including the other person's balance."""

from random import Random

from cf_route import _subtotal, _text

_TRAIN = ('Beth Mark Jay Erin Omar Lou Emma Jade Mel Harry Ian Kat Theo Violet Sofie Ben',
          'shells tickets marbles peaches badges cards stickers coins pens pencils stamps buttons')
_DEV = ('Bella Ellis Fraser Kira Mina Ruth Gabe Lia', 'cherries beads pins magnets')


def group(split, index, numbers):
    """Hold the owner, recipient and events fixed while changing what counts as an answer."""
    rng = Random(f'transfer:{split}:{index}')
    dev = split == 'dev'
    names, goods = _DEV if dev else _TRAIN
    owner, other = rng.sample(names.split(), 2)
    item = rng.choice(goods.split())
    start, a, b = numbers
    # Buying before the transfer changes the intermediate value, but not the final one.
    bought = rng.choice((True, False))
    first, last = (a, -b) if bought else (-a, b)
    moved = b if bought else a
    available = [n for n in range(2, 29) if n + moved not in (start, start + first, start + first + last)]
    initial = rng.choice(available)
    opening = [f'{owner} had {start} {item}.', f'{other} had {initial} {item}.']
    rng.shuffle(opening)
    take = rng.choice((f'{owner} gave {other} {moved}', f'{other} took {moved} from {owner}',
                       f'{owner} passed {moved} to {other}'))
    gain = rng.choice((f'{owner} bought {max(first, last)} more', f'{owner} found another {max(first, last)}'))
    if dev:
        opening = [f'Their {item} to begin with: {other} {initial}, {owner} {start}.']
        take = f'{other} received {moved} from {owner}'
        gain = f'{owner} picked up another {max(first, last)}'
    events = [gain, take] if bought else [take, gain]
    scene = ' '.join([*opening, f'{events[0]}. Then {events[1]}.'])
    final, recipient = start + first + last, initial + moved
    if dev:
        prompts = (f'How many did {owner} have to begin with?', f'How many did {owner} hold between events?',
                   f'Where does that leave {owner}, in numbers?', f'What number does {other} finish with?',
                   f'Is {owner} left with more than {other}?', 'Which person ends up with the most?')
    else:
        prompts = (rng.choice((f'How many {item} did {owner} start with?', f'Give the original count for {owner}.')),
                   rng.choice((f'What did {owner} have after only the first change?',
                               f'How many did {owner} have just before the last event?')),
                   rng.choice((f'How many {item} does {owner} have now?', f'What is the final count for {owner}?')),
                   rng.choice((f'How many {item} does {other} have now?', f'What is the final count for {other}?')),
                   f'Does {owner} now have more {item} than {other}?',
                   rng.choice(('Who has more now?', f'Who ends up with more {item}?')))
    labels = (start, start + first, final, recipient, 'YES' if final > recipient else 'NO',
              owner if final > recipient else other)
    tasks = ('initial', 'intermediate', 'final', 'other', 'binary', 'extract')
    rows = []
    for task, question, answer in zip(tasks, prompts, labels, strict=True):
        if task == 'binary':
            suffix = ' Answer YES or NO.'
        elif task == 'extract':
            suffix = ' Just the name.'
        else:
            suffix = rng.choice(('', ' Just the number.', ' Digits only.', ''))
        question += suffix
        content = f'{scene} {question}' if index % 4 else f'{question}\n{scene}'
        case = {'pair': f'people-{split}-{index}', 'task': task, 'tools': [],
                'messages': [{'role': 'user', 'content': content}], 'target': _text(answer)}
        if task == 'final':
            case['plan'] = _subtotal(start, first, last)
        rows.append(case)
    return rows
