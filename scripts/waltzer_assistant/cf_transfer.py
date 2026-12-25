"""Public regressions and controlled transfer probes, never training data."""

from collections import defaultdict
from itertools import batched, islice
from pathlib import Path
from random import Random

from assistant_panels import _public, v3_cases
from evidence_lessons import reviews
from external_transfer import menus
from foundation_data import _rows
from switch_score import _requests, _sealed


def _answer(text):
    """Use a strict literal for these short responses."""
    return {'role': 'assistant', 'content': text}


def arithmetic():
    """Hold the result fixed across notation, story, perspective and two successive updates."""
    for count in range(5, 13):
        for change in range(2, count):
            if count == 2 * change:
                # Exactly the operand support of cf_logic._math, independently of sampling.
                continue
            # Reach the same count by doing one more in-range transaction.
            opening = (f'Sally has {count + 2} apples. Sally gives away 2 apples.'
                       if count < 9 else f'Sally has {count - 2} apples. Sally gets 2 apples.')
            for direction, verb, sign, other in (
                (1, 'gets', '+', f'John gives Sally {change} apples.'),
                (-1, 'gives away', '-', f'John takes {change} apples from Sally.'),
            ):
                result = count + direction * change
                action = f'Sally {verb} {change} apples.'
                for task, question, answer in (
                    ('expression', f'What is {count} {sign} {change}?', result),
                    ('story', f'Sally has {count} apples. {action}', result),
                    ('perspective', f'Sally has {count} apples. {other}', result),
                    ('two_steps', f'{opening} {action}', result),
                    ('larger', f'Sally has {count + 8} apples. {action}', result + 8),
                ):
                    if task != 'expression':
                        question += ' How many apples does Sally have now?'
                    yield {'task': task, 'pair': f'{task}:{count}:{change}', 'tools': [],
                           'messages': [{'role': 'user', 'content': question + ' Just the number.'}],
                           'target': _answer(str(answer))}


def _first(task, case):
    """Predict only the first reply, discarding any subsequent execution trace."""
    user, target = case['messages'][:2]
    if user['role'] != 'user' or target['role'] != 'assistant':
        raise ValueError(f'Unexpected first turn in {task}')
    return {'task': task, 'tools': case['tools'], 'messages': [user], 'target': target}


def _orders(task, index, case):
    """Present each real function with its menu in both orders."""
    row = _first(task, case)
    row['pair'] = f'transfer-{task}-{index}'
    yield row
    yield {**row, 'task': task + '_reverse', 'tools': row['tools'][::-1]}


def _v3():
    """Draw across schemas and task IDs rather than taking a contiguous schema block."""
    groups = defaultdict(list)
    for variant, index, case in v3_cases():
        if variant == 'value':
            break
        if variant == 'v3' and len(case['tools']) > 1 and 'tool_call' in case['messages'][1]:
            meta = case['execution']
            groups[meta['schema_id'], meta['task_id']].append((index, case))
    rng = Random(311)
    buckets = list(groups.values())
    for bucket in buckets:
        rng.shuffle(bucket)
    remaining = 96
    while buckets:
        rng.shuffle(buckets)
        for bucket in buckets:
            index, case = bucket.pop()
            yield from _orders('v3', index, case)
            remaining -= 1
            if not remaining:
                return
        buckets = [bucket for bucket in buckets if bucket]
    raise ValueError('Insufficient v3 multi-tool calls')


def _spent():
    """Replay the scored switch panel with its original opaque labels, undoing wire spaces."""
    services, problems = _sealed()
    for i, (case, label) in enumerate(problems):
        prompt = case['messages'][0]['content'].removeprefix(' ')
        yield {'task': 'deduction', 'pair': f'transfer-deduction-{i // 2}', 'tools': [],
               'messages': [{'role': 'user', 'content': prompt}], 'target': _answer(label)}
    for i, (case, _) in enumerate(_requests(services, final=True)):
        row = _first('opaque', case)
        user = row['messages'][0]
        user['content'] = user['content'].removeprefix(' ')
        call = row['target']['tool_call']
        call['arguments'] = [value.removeprefix(' ') for value in call['arguments']]
        yield {**row, 'pair': f'transfer-opaque-{i // 4}'}


def cases(old_lab: Path):
    """Yield unspaced first-turn decisions using the original loaders and digest checks."""
    # menus already shuffles distinct target names and rotates the correct position.
    api = menus(old_lab)
    for i in range(96):
        positive, absent = next(api)
        yield from _orders('api', i, positive)
        yield {'task': 'api_missing', **absent, 'target': _answer('UNAVAILABLE')}
    yield from _v3()
    for row in Random(311).sample(list(_rows(old_lab / 'external', 'svamp', 'train')), 96):
        question = row['Body'] + ' ' + row['Question'] + ' Give just the number.'
        yield {'task': 'svamp', 'tools': [], 'messages': [{'role': 'user', 'content': question}],
               'target': _answer(str(row['Answer']))}
    yield from _spent()
    # The public panel starts with 96 YES passages, then 96 NO passages.
    public = _public(old_lab, 'validation')
    for i, (task, case) in enumerate(islice(public, 192)):
        if i % 96 < 32:
            yield _first(task, case)
    pairs = batched(reviews(old_lab, training=False), 2, strict=True)
    for i in range(32):
        for case in next(pairs):
            yield {**_first('cad', case), 'pair': f'transfer-cad-{i}'}
