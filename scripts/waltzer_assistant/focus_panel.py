"""Lock development and confirmation sets before training. No calls are dispatched.

uv run --locked python scripts/waltzer_assistant/focus_panel.py "$fork" reserve
uv run --locked python scripts/waltzer_assistant/focus_panel.py "$fork" dev CHECKPOINT ...
Use confirm only after freezing the winner. Never select by the confirmation score.
"""

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from itertools import batched, product
from pathlib import Path
from random import Random

import focus_language
import focus_people
import focus_services
import focus_text
from cf_plan import _checked, _key, completion, operation, prefix
from cf_route_score import _score
from lesson_plan import BATCH
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256


def triples(split):
    """Reserve buckets 3 and 4 for development and confirmation, across both kinds of story."""
    allowed = {'train': {0, 1, 2}, 'dev': {3}, 'confirm': {4}}[split]
    return [(s, a, b) for s, a, b in product(range(5, 33), range(1, 10), range(1, 10))
            if a != b and a + b < s and (17 * s + 11 * a + 7 * b) % 5 in allowed]


def cases(split):
    """Use independent authors for confirmation rather than a seed change in the lesson templates."""
    if split == 'confirm':
        import focus_sealed_questions
        import focus_sealed_tools

        yield from focus_sealed_questions.cases()
        yield from focus_sealed_tools.cases()
        return
    for index, numbers in enumerate(Random(901).sample(triples('dev'), 96)):
        yield from focus_language.group('dev', index, numbers, natural=True)
        yield from focus_people.group('dev', index, numbers)
        yield from focus_text.group('dev', index)
        yield from focus_services.group('dev', index)


def _digest(rows):
    """Bind both the input and the grading key, including simulated follow-up values."""
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def check_group(tokenizer, rows, numbers):
    """Verify complete targets and any shared dialogue branch without querying a model."""
    if len({case['pair'] for case in rows}) != 1 or len(rows) != BATCH:
        raise ValueError('Expected six views of the same scene')
    for case in rows:
        target = completion(tokenizer, case['target'])
        if 'plan' in case:
            match = re.fullmatch(r'(\d+)([+-]\d+)=(\d+);(\d+)([+-]\d+)', case['plan'])
            start, first, mid, carried, last = map(int, match.groups())
            if ((start, abs(first), abs(last)) not in numbers or start + first != mid or carried != mid
                    or str(mid + last) != case['target']['content']):
                raise ValueError(f'Invalid subtotal or split in {case["pair"]}')
            target = operation(tokenizer, case) + target
        _checked(tokenizer, case, target)
    by_task = {case['task']: case for case in rows}
    if 'call' in by_task:
        call, ask = by_task['call'], by_task['ask']
        proposal = call['target']['tool_call']
        tool = next(t for t in call['tools'] if t['name'] == proposal['name'])
        lost = proposal['arguments'][tool['parameters'].index(ask['missing'])]
        if (ask['tools'] != call['tools'] or lost not in ask['supply'] or call['answer'] not in call['result']
                or ask['target']['content'] != f'Which {ask["missing"]}?'):
            raise ValueError(f'Inconsistent interaction in {call["pair"]}')


def reserve(lab):
    """Write hashes, not evaluation targets, for trainers to check both new lessons and replay."""
    path = lab / 'base/tokenizer.json'
    tokenizer = Tokenizer.load(path)
    lock = {'tokenizer': _sha256(path), 'panels': {}}
    keys = set()
    for split in ('dev', 'confirm'):
        rows = list(cases(split))
        numbers = set(triples(split))
        seen = set()
        for group in batched(rows, BATCH, strict=True):
            check_group(tokenizer, group, numbers)
            for case in group:
                prompt = prefix(tokenizer, case)
                if len(prompt) + 64 > 1024:
                    raise ValueError('Insufficient context for an evaluation turn')
                seen.add(_key(prompt).hex())
        if len(seen) != len(rows) or seen & keys:
            raise ValueError(f'Duplicated evaluation prompt: {split}, {len(rows)} rows, {len(seen)} unique')
        keys.update(seen)
        lock['panels'][split] = _digest(rows)
        print(split, len(rows), len({r['pair'] for r in rows}), Counter(r['task'] for r in rows), _digest(rows))
    lock['keys'] = sorted(keys)
    with (lab / 'focus-lock.json').open('x') as stream:
        json.dump(lock, stream)


def locked(lab):
    """Ensure the same tokenizer is used by the split audit, lessons and scoring."""
    lock = json.loads((lab / 'focus-lock.json').read_bytes())
    if _sha256(lab / 'base/tokenizer.json') != lock['tokenizer']:
        raise ValueError('The tokenizer changed after locking evaluation')
    return lock


def held_out(lab):
    """These serialized prefixes are excluded from training, including strategy mining."""
    return {bytes.fromhex(k) for k in locked(lab)['keys']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    parser.add_argument('action', choices=('reserve', 'dev', 'confirm'))
    parser.add_argument('checkpoints', type=Path, nargs='*')
    args = parser.parse_args()
    if args.action == 'reserve':
        reserve(args.lab)
    else:
        if not args.checkpoints:
            parser.error('Supply one or more frozen checkpoints')
        panel = list(cases(args.action))
        if _digest(panel) != locked(args.lab)['panels'][args.action]:
            raise ValueError('Evaluation changed after the lock')
        for checkpoint in args.checkpoints:
            _score(args.lab, checkpoint, 'focus-' + args.action, panel)
