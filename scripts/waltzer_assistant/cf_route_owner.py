"""Keep three quantities in view while changing which two belong to the question.

uv run --locked python scripts/waltzer_assistant/cf_route_owner.py "$fork" prepare keys-copy
uv run --locked python scripts/waltzer_assistant/cf_route_owner.py "$fork" score CHECKPOINT ...
"""

import argparse
import json
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

import cf_logic
from cf_plan import _key, prefix
from cf_route import _batch, _subtotal, _text
from cf_route_score import _score
from cf_subtotal import _operands
from lesson_plan import Plan
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256


def _scene(split, index, numbers):
    """Swap only the actor on a movement, or substitute a second person's initial count."""
    rng = Random(f'owner:{split}:{index}')
    start, a, b = numbers
    x, y = (rng.choice((v, -v)) for v in (a, b))
    if split == 'train':
        owner, other = rng.sample(('Lucy', 'Meg', 'Hugo', 'Joel', 'Amy', 'Alex', 'Zoe', 'Sam', 'Dan', 'Ivy'), 2)
        item = rng.choice(('cards', 'badges', 'stickers', 'buttons', 'stamps', 'pens', 'tickets'))
        verb = rng.choice(('has', 'starts with', 'owns', 'holds'))
        verbs = (('buys', 'sells'), ('gets', 'gives away'), ('gains', 'loses'), ('collects', 'hands out'))
        ask = rng.choice((f'How many {item} does {owner} have now?', f'What is the final count for {owner}?',
                          f'How many {item} does {owner} have left?'))
        initial = f'How many {item} did {owner} start with?'
        hint = rng.choice((' Just the number.', ' Digits only.', ' Answer with a number.'))
    else:
        owner, other = rng.sample(('Gail', 'Theo', 'Jess', 'Rita', 'Gus', 'Paul'), 2)
        item = rng.choice(('shells', 'ribbons', 'straws', 'flowers'))
        verb = rng.choice(('begins with', 'is holding'))
        verbs = (('receives', 'donates'), ('picks up', 'gives up'))
        ask = f'What number of {item} does {owner} have in the end?'
        initial = f'What was the initial number of {item} for {owner}?'
        hint = ' Respond with digits only.'
    first, second = rng.choice(verbs), rng.choice(verbs)
    start_fact = f'{owner} {verb} {start} {item}.'
    unrelated = f'{other} {verb} {a} {item}.'
    join = rng.choice((' ', ' Then ', ' Later, '))
    menu = cf_logic._menu(rng, split)
    state = index % 3

    def example(take_first, take_second, change, *, read=False):
        """Only movements of the requested person contribute to the final number."""
        left = f'{owner if take_first else other} {first[x < 0]} {a} {item}.'
        right = f'{owner if take_second else other} {second[change < 0]} {b} {item}.'
        full = [start_fact, left, right]
        if not take_first and state:
            full[:2] = (start_fact, unrelated) if state == 1 else (unrelated, start_fact)
        simple = [start_fact, left if take_first else right]
        value = start if read else start + x * take_first + change * take_second
        task = 'read' if read else 'two' if take_first and take_second else 'one'
        case = {'task': task, 'tools': menu, 'pair': f'owner-{split}-{index}', 'target': _text(value)}
        if task == 'two':
            case['plan'] = _subtotal(start, x, change)

        def render(facts):
            """Keep sentence boundaries and the output instruction constant within each pair."""
            content = ' '.join(facts[:-1]) + join + facts[-1] + ' ' + (initial if read else ask) + hint
            return {**case, 'messages': [{'role': 'user', 'content': content}]}

        return render(simple if task == 'one' else full), render(full)

    for delta in (y, -y):
        yield example(True, True, delta)
        yield example(False, True, delta)
    yield example(True, False, y)
    yield example(True, True, y, read=True)


def diagnostic():
    """Use unfamiliar language, names and triples for every ownership group."""
    for i, numbers in enumerate(Random(910).sample(list(_operands({3})), 96)):
        for _, case in _scene('dev', i, numbers):
            yield case


def prepare(lab, parent):
    """Teach identical outputs, varying only the presence of the irrelevant sentence."""
    path = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(path)
    held = {_key(prefix(tokenizer, row)) for row in diagnostic()}
    pool = list(_operands({0, 1, 2}))
    rng = Random(12307)
    plans = ('owner-short', 'owner-full')
    seen = {name: {} for name in plans}
    with ExitStack() as stack:
        def source(name):
            """Read the actual prior plan, not a reconstruction of the sampler state."""
            file = lab / f'{name}.jsonl'
            info = json.loads(file.with_suffix('.json').read_bytes())
            if _sha256(file) != info['sha256'] or _sha256(path) != info['tokenizer']:
                raise ValueError(f'Changed curriculum: {name}')
            return stack.enter_context(file.open())

        general = islice(source('broad-direct'), 17400, None)
        # Sample only the signature and routing additions, not the broad replay.
        review = [(name, batch) for name, batch in map(json.loads, source(parent)) if name.startswith('keys_')]
        draws = iter(rng.sample(review, 600))
        arms = [Plan(lab, name, stack) for name in plans]
        for block in range(300):
            order = ['general'] * 5 + ['review'] * 2 + [3 * block + i for i in range(3)]
            rng.shuffle(order)
            for kind in order:
                if isinstance(kind, int):
                    siblings = _scene('train', kind, rng.choice(pool))
                    for arm, rows in zip(arms, zip(*siblings, strict=True), strict=True):
                        _, batch = _batch(tokenizer, rows, held, seen[arm.path.stem])
                        arm.add('ownership', batch, shared=False)
                else:
                    family, batch = json.loads(next(general)) if kind == 'general' else next(draws)
                    for arm in arms:
                        arm.add(family, batch)
        if arms[0].targets.digest() != arms[1].targets.digest():
            raise ValueError('The two arms have different supervision')
        for arm in arms:
            arm.finish()
    print('OWNERSHIP unique story prompts', {k: len(v) for k, v in seen.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    tasks = parser.add_subparsers(dest='action', required=True)
    tasks.add_parser('prepare').add_argument('parent', choices=('keys-normal', 'keys-copy'))
    tasks.add_parser('score').add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.lab, args.parent)
    else:
        dataset = list(diagnostic())
        for checkpoint in args.checkpoints:
            _score(args.lab, checkpoint, 'ownership', dataset)
