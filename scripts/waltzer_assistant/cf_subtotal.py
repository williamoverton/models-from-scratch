"""Teach two successive changes with direct answers, an equation, or a running subtotal.

uv run --locked python scripts/waltzer_assistant/cf_subtotal.py "$fork"
Train each plan from the same broad-direct/step-8000.pt parent.
"""

import argparse
import json
from contextlib import ExitStack
from itertools import batched, islice, product
from pathlib import Path
from random import Random

from cf_plan import _checked, _key, completion, lesson, operation, prefix
from lesson_plan import Plan
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

PARENT = 8000
ARMS = ('direct', 'equation', 'subtotal')


def _operands(buckets):
    """Hold out whole unsigned triples: different directions never cross splits."""
    for start, a, b in product(range(5, 33), range(1, 10), range(1, 10)):
        if a == b or a + b >= start:
            continue
        if start <= 10 and a == 2:
            # Keep the small apple probe's two-step operands out of this curriculum.
            continue
        if (17 * start + 11 * a + 7 * b) % 5 in buckets:
            yield start, a, b


def _scene(rng, numbers, novel=False):
    """Change each event independently. A one-event prefix is the matched short control."""
    start, a, b = numbers
    if novel:
        owner, other = rng.sample(('Jules', 'Erin', 'Owen', 'Sara', 'Glen', 'Jack', 'Wendy', 'Mara'), 2)
        item = rng.choice(('pins', 'vouchers', 'comics', 'posters', 'tickets'))
        initial = f'{owner} begins the day with {start} {item}.'
        phrases = (('collects', 'gives up'), ('picks up', 'loses'), ('receives', 'donates'))
        request = f'What number of {item} is left with {owner}? Reply in digits only.'
    else:
        owner, other = rng.sample(('Nina', 'Dan', 'Kim', 'Hugo', 'Maya', 'Ada', 'Omar', 'Joel',
                                   'Amy', 'Robin', 'Beth', 'Luis', 'Felix', 'Jenny'), 2)
        item = rng.choice(('buttons', 'cards', 'coins', 'pencils', 'stickers', 'stamps', 'tokens', 'marbles'))
        verb = rng.choice(('has', 'holds', 'starts with', 'owns'))
        initial = f'{owner} {verb} {start} {item}.'
        phrases = (('gets', 'gives away'), ('buys', 'sells'), ('gains', 'loses'), ('receives', 'hands out'))
        request = rng.choice((f'How many {item} does {owner} have now?', f'How many does {owner} have left?',
                              f'What is the final count for {owner}?'))
        request += rng.choice((' Just the number.', ' Digits only.', ' Answer with a number.'))

    def actions(amount):
        """Keep subject and phrasing fixed across the sign flip."""
        if rng.randrange(4) == 0:
            if novel:
                return (f'{other} passes {amount} {item} to {owner}.',
                        f'{other} borrows {amount} {item} from {owner}.')
            return (f'{other} gives {owner} {amount} {item}.', f'{other} takes {amount} {item} from {owner}.')
        return tuple(f'{owner} {word} {amount} {item}.' for word in rng.choice(phrases))

    first, second = actions(a), actions(b)
    connector = rng.choice((' ', ' Then ', ' Later, '))
    for i, x in enumerate((a, -a)):
        value = start + x
        opening = f'{initial} {first[i]}'
        for j, y in enumerate((b, -b)):
            yield {'tools': [], 'task': 'two', 'messages': [
                {'role': 'user', 'content': opening + connector + second[j] + ' ' + request}],
                'target': {'role': 'assistant', 'content': str(value + y)},
                'equation': f'{start}{x:+}{y:+}', 'subtotal': f'{start}{x:+}={value};{value}{y:+}'}
        yield {'tools': [], 'task': 'one', 'messages': [{'role': 'user', 'content': opening + ' ' + request}],
               'target': {'role': 'assistant', 'content': str(value)}}


def cases():
    """Compare unseen operands in familiar language and with new entities and wording."""
    rng = Random(1531)
    for i, numbers in enumerate(rng.sample(list(_operands({3})), 96)):
        for novel, tag in ((False, 'familiar'), (True, 'novel')):
            for case in _scene(rng, numbers, novel):
                task = f"{tag}_{case['task']}"
                yield {**case, 'task': task, 'pair': f'{task}:{i}'}


def prepare(lab, *, ledger):
    """Use 60% fresh continuation of the direct plan and 40% matched transaction scenes."""
    if ledger:
        from cf_ledger import groups, scene
        stage, arms, make_scene = 'ledger', ('direct', 'subtotal'), scene
        evaluation = (row for group in groups() for row in group)
        # The previous stage consumed 3,600 continuation updates after the 8K fork.
        offset, blocks, seed = PARENT + 3600, 300, 12917
    else:
        stage, arms, make_scene = 'balance', ARMS, _scene
        evaluation = cases()
        offset, blocks, seed = PARENT, 600, 7451
    source = lab / 'broad-direct.jsonl'
    info = json.loads(source.with_suffix('.json').read_bytes())
    tokens = lab / 'base/tokenizer.json'
    if _sha256(source) != info['sha256'] or _sha256(tokens) != info['tokenizer']:
        raise ValueError('Changed parent curriculum or tokenizer')
    tokenizer = Tokenizer.load(tokens)
    held = {_key(prefix(tokenizer, row)) for row in evaluation}
    rng = Random(seed)
    pool = list(_operands({0, 1, 2}))
    used = set()
    with source.open() as replay, ExitStack() as stack:
        plans = {arm: Plan(lab, f'{stage}-{arm}', stack) for arm in arms}
        remaining = islice(replay, offset, None)
        for _ in range(blocks):
            order = [True] * 4 + [False] * 6
            rng.shuffle(order)
            for new_scene in order:
                if not new_scene:
                    family, rows = json.loads(next(remaining))
                    for plan in plans.values():
                        plan.add(family, rows)
                    continue
                batches = {arm: [] for arm in arms}
                for case in make_scene(rng, rng.choice(pool)):
                    prompt = prefix(tokenizer, case)
                    key = _key(prompt)
                    if key in held:
                        raise ValueError('Development question present in training')
                    used.add(key)
                    final = completion(tokenizer, case['target'])
                    for arm, batch in batches.items():
                        output = final
                        if arm != 'direct' and case['task'] == 'two':
                            output = operation(tokenizer, {'plan': case[arm]}) + final
                        _checked(tokenizer, case, output)
                        batch.append(lesson(prompt, output))
                for arm, plan in plans.items():
                    plan.add('balances', batches[arm], shared=False)
        for plan in plans.values():
            plan.finish()
    print('PAIRED', len(used), 'distinct transaction prompts;', len(held), 'held out;', len(pool), 'training triples')


def _interleave(lab):
    """Keep every batch, moving one ledger update after every two story-stage updates."""
    tokenizer = _sha256(lab / 'base/tokenizer.json')
    for arm in ('direct', 'subtotal'):
        with ExitStack() as stack:
            streams = []
            for stage in ('balance', 'ledger'):
                source = lab / f'{stage}-{arm}.jsonl'
                info = json.loads(source.with_suffix('.json').read_bytes())
                if _sha256(source) != info['sha256'] or tokenizer != info['tokenizer']:
                    raise ValueError(f'Changed curriculum or tokenizer: {source}')
                streams.append(stack.enter_context(source.open()))
            balance, ledger = streams
            plan = Plan(lab, f'mixed-{arm}', stack)
            for pair, other in zip(batched(balance, 2, strict=True), ledger, strict=True):
                for line in (*pair, other):
                    name, rows = json.loads(line)
                    plan.add(name, rows, shared=name != 'balances')
            plan.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ledger', action='store_true', help='Continue with lookup and calculation scenes')
    mode.add_argument('--mix', action='store_true', help='Interleave the existing balance and ledger plans')
    args = parser.parse_args()
    if args.mix:
        _interleave(args.lab)
    else:
        prepare(args.lab, ledger=args.ledger)
