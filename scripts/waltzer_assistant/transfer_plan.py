"""Mix fresh v3 tool requests with questions that change the decision, not just the label.

uv run --locked python scripts/waltzer_assistant/transfer_plan.py "$lab"
uv run --locked python scripts/waltzer_assistant/word_boundaries.py "$lab" transfer transfer-words
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random

import availability_lessons
import evidence_lessons
import quantity_lessons
import reason_lessons
import state_lessons
import tool_lessons
from lesson_plan import BATCH, Plan, _general, encode, original_calls
from model_tokenizer import Tokenizer

MIX = {'v3': 30, 'availability': 14, 'lookup': 2, 'ordered': 2, 'decline': 2,
       'state': 6, 'quantity': 8, 'logic': 3, 'arithmetic': 4, 'tracking': 2,
       'entailment': 6, 'sentiment': 3, 'paragraph': 8, 'general': 10}
BLOCKS = 240


def _fresh_cases(lab):
    """Keep generators independent of update order and start past the pilot's indices."""
    evidence = {'entailment': evidence_lessons.entailment(lab, training=True),
                'sentiment': evidence_lessons.reviews(lab, training=True), 'paragraph': evidence_lessons.reading(lab)}
    matched = {'state': state_lessons.group, 'quantity': quantity_lessons.group,
               'availability': availability_lessons.group}
    rng = Random(182)
    counts = Counter()
    for _ in range(BLOCKS):
        groups = list(Counter(MIX).elements())
        rng.shuffle(groups)
        for family in groups:
            index = counts[family]
            counts[family] += 1
            if family in ('v3', 'general'):
                yield family, []
                continue
            if family in evidence:
                batch = [next(evidence[family]) for _ in range(BATCH)]
            elif family in matched:
                batch = matched[family](index)
            else:
                provider = reason_lessons if family in ('logic', 'arithmetic', 'tracking') else tool_lessons
                batch = [provider.lesson('train', family, 100000 + BATCH * index + j) for j in range(BATCH)]
            if not batch[0]['tools'] and rng.randrange(4) == 0:
                # Supply an unrelated catalog with no reason to invoke a function.
                menu = availability_lessons.group(500000 + rng.randrange(100000))[0]['tools']
                for case in batch:
                    case['tools'] = menu
            rng.shuffle(batch)
            yield 'ground' if family == 'paragraph' else family, batch


def prepare(lab):
    """Bind a single 24K schedule to both the ordinary and word-boundary representations."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    calls = original_calls(lab, BLOCKS * BATCH * MIX['v3'], 182)
    general = _general(lab, tokenizer, skip=80)
    tasks = Counter()
    with ExitStack() as stack:
        plan = Plan(lab, 'transfer', stack)
        for family, cases in _fresh_cases(lab):
            if family == 'v3':
                rows = [next(calls) for _ in range(BATCH)]
            elif family == 'general':
                family, rows = next(general)
            else:
                rows = [encode(tokenizer, x) for x in cases]
                tasks.update(x['execution']['task_id'] for x in cases if family in ('availability', 'state', 'quantity'))
            if len(rows) != BATCH:
                raise ValueError('Incomplete contrast batch')
            plan.add(family, rows)
        plan.finish()
    print('Contrast tasks', tasks, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
