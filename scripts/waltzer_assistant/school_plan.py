"""Teach calculator routing on varied language and probe the role of the question.

uv run --locked python scripts/waltzer_assistant/school_plan.py "$lab" neighbour-words
Run school_problems.py first. No downloaded code is executed.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
from random import Random

from calculation_lessons import _DIGITS, _OPERATORS, _USE, _tool_request
from foundation_data import turns
from lesson_plan import BATCH, Plan, encode
from model_tokenizer import Tokenizer
from priority_plan import _replay
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_row

_SOURCE = 'b3a31cea9d074e1dc96703c9475764f2c7722b321f56f64c2d846727d04aba4a'
_NOISE = (
    'The library closes at {}:00.', 'There are {} seats on the bus.', 'The room has {} windows.',
    'A nearby studio owns {} cameras.', 'The bus route number is {}.', 'A different shop sold {} pizzas.',
    'The tree outside is {} years old.', 'Across the street there are {} benches.',
)
_NAMES = ('Mel', 'Andy', 'Cam', 'Dylan', 'Howard', 'Lou', 'Vin', 'Hector', 'Ben', 'Beth', 'Sara', 'Jules')
_ITEMS = ('posters', 'vouchers', 'medals', 'postcards', 'candles', 'mugs', 'flowers', 'tokens', 'plates')


def _natural(lab, rng):
    """Use each question at most once per mode; favor small numbers for unaided responses."""
    source = lab / 'school.json'
    if _sha256(source) != _SOURCE:
        raise ValueError('Wrong one-operation TinyGSM source')
    by_sign = defaultdict(list)
    for text, op, a, b in json.loads(source.read_bytes()):
        by_sign[op].append((text, op, a, b))
    plans = {}
    for mode, counts in [('school_call', (1600, 4000, 4400, 4400)), ('school_plain', (1440, 3000, 2580, 2580))]:
        rows = []
        for op, count in zip('+-*/', counts, strict=True):
            pool = by_sign[op]
            if mode == 'school_plain':
                pool = [r for r in pool if max(r[2:]) <= 100 and _OPERATORS[op][0](*r[2:]) <= 200]
            rows.extend(rng.sample(pool, count))
        rng.shuffle(rows)
        plans[mode] = iter(rows)
    return plans


def _distract(rng, problem):
    """Insert an independent sentence without offering another copy of either operand or the answer."""
    text, op, a, b = problem
    if rng.random() < .5:
        return problem
    noise = rng.choice(_NOISE)
    pool = range(1, 13) if ':00' in noise else range(2, 81)
    number = rng.choice([n for n in pool if n not in (a, b, _OPERATORS[op][0](a, b))])
    noise = noise.format(number)
    # Avoid splitting proper names such as "Mr. Rivera".
    endings = re.finditer(r'[.!] (?=(?:How|Which|What|If|There|Find) )', text)
    cut = rng.choice([0, *(m.end() for m in endings)])
    return text[:cut] + noise + ' ' + text[cut:], op, a, b


def _contrast(rng):
    """Vary the last question only: total vs difference, or grouped count vs equal share."""
    item, other = rng.sample(_ITEMS, 2)
    if rng.randrange(2):
        x, y, z = rng.sample(_NAMES, 3)
        a, b = sorted(rng.sample(range(2, 36), 2), reverse=True)
        c = rng.choice([k for k in range(2, 36) if k not in (a, b, a + b, a - b)])
        facts = [f'{x} has {a} {item}.', f'{y} owns {b} {item}.', f'{z} has {c} {item}.']
        rng.shuffle(facts)
        story = ' '.join(facts)
        together = rng.choice((f'How many {item} do {x} and {y} have together?', f'What is the total for {x} and {y}?'))
        difference = rng.choice((f'How many more {item} does {x} have than {y}?', f'How many fewer does {y} have than {x}?'))
        return (f'{story} {together}', '+', a, b), (f'{story} {difference}', '-', a, b)
    n, each = rng.sample(range(2, 15), 2)
    share = rng.choice([k for k in range(2, 15) if k not in (n, each, n * each) and k * n != each])
    container = rng.choice(('cartons', 'crates', 'boxes', 'baskets'))
    facts = [f'Each contains {each} {item}.', f'We also distribute {share * n} {other} evenly among them.']
    rng.shuffle(facts)
    story = f'We have {n} {container}. ' + ' '.join(facts)
    total = f'{story} How many {item} are there in total?'
    per = f'{story} How many {other} are in each of the {container}?'
    return (total, '*', n, each), (per, '/', share * n, n)


def _conversation(rng, task, use_tool):
    """Not all numerical prompts ask explicitly for a calculator or prescribe a reply format."""
    question, op, a, b = task
    answer = str(_OPERATORS[op][0](a, b))
    if use_tool:
        case = _tool_request(rng, question, op, a, b, answer)
        if rng.randrange(3) == 0:
            prompt = case['messages'][0]['content']
            prefix = next(s for s in _USE if prompt.startswith(s))
            case['messages'][0]['content'] = prompt.removeprefix(prefix + ' ')
        return case
    if rng.randrange(3):
        prompt = f'{question} {rng.choice(_DIGITS)}'
    else:
        prompt = question
        answer = f'{a} {op} {b} = {answer}.'
    return turns('school', [(prompt, answer)])


def prepare(lab, negatives):
    """Mix new numeric stories with previously selected general instruction and tool lessons."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    rng = Random(14079)
    problems = _natural(lab, rng)
    replay = {
        'actions': _replay(lab, 'ordinary-words', {'v3', 'bind'}),
        'control': _replay(lab, 'assisted-words', {'fields', 'removal', 'public', 'literal', 'composed'}),
        'decision': _replay(lab, negatives, {'contrast'}),
        'reading': _replay(lab, 'ordinary-words', {'story', 'common', 'ground', 'ropes', 'quartz'}),
        'general': _replay(lab, 'uniform-words', {'chat', 'dialogue', 'entailment', 'sentiment', 'bool',
                                                 'logic', 'tracking', 'state', 'quantity', 'short', 'format'}),
        'symbol': _replay(lab, 'assisted-words', {'equation'}),
    }
    stats = Counter()
    with ExitStack() as stack:
        plan = Plan(lab, 'school-words', stack)
        for _ in range(160):
            schedule = (['school_call'] * 15 + ['school_plain'] * 10 + ['focus'] * 8 + ['symbol'] * 3 +
                        ['actions'] * 26 + ['control'] * 10 + ['decision'] * 6 + ['reading'] * 12 + ['general'] * 10)
            rng.shuffle(schedule)
            for mode in schedule:
                if mode in replay:
                    plan.add(*next(replay[mode]))
                    continue
                if mode == 'focus':
                    cases = []
                    for _ in range(BATCH // 2):
                        first, second = _contrast(rng)
                        tool, seed = rng.randrange(3) != 0, rng.getrandbits(64)
                        cases.extend(_conversation(Random(seed), p, tool) for p in (first, second))
                else:
                    cases = [_conversation(rng, _distract(rng, next(problems[mode])), mode == 'school_call')
                             for _ in range(BATCH)]
                plan.add(mode, [spaced_row(tokenizer, mode, encode(tokenizer, case), stats) for case in cases])
        plan.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('negatives', choices=('neighbour-words', 'distant-words'))
    args = parser.parse_args()
    prepare(args.lab, args.negatives)
