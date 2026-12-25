"""Same word problems, two uses of the second presentation: an equation or a tool call.

uv run --locked python scripts/waltzer_assistant/study_plan.py "$lab"
uv run --locked python scripts/waltzer_assistant/word_boundaries.py "$lab" worked worked-words
uv run --locked python scripts/waltzer_assistant/word_boundaries.py "$lab" assisted assisted-words
"""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

import calculation_lessons
import required_fields
from binding_plan import _assistant_replay
from lesson_plan import BATCH, Plan, encode, original_calls
from model_tokenizer import Tokenizer
from qualitative_pairs import quartz, ropes
from tool_calling.prepare_data import _sha256

_BLOCKS = 160
_MIX = {'digits': 14, 'alternative': 14, 'equation': 4, 'fields': 12, 'quartz': 5, 'ropes': 6,
        'v3': 17, 'general': 15, 'dispatch': 13}


def _dispatch(lab):
    """Keep exact copying, composed decisions and tool removal in both forks."""
    path = lab / 'dispatch.jsonl'
    if _sha256(path) != json.loads(path.with_suffix('.json').read_bytes())['sha256']:
        raise ValueError('Dispatch plan changed')
    with path.open() as stream:
        for line in stream:
            name, rows = json.loads(line)
            if name in ('public', 'removal', 'literal', 'composed'):
                yield name, rows


def _contrast_batches(source, lab):
    """Draw without replacement per pass and keep both questions in the same update."""
    rng = Random(370)
    pairs = list(source(lab / 'external', 'train'))
    batch = []
    while True:
        rng.shuffle(pairs)
        for pair in pairs:
            batch.extend(pair)
            if len(batch) == BATCH:
                rng.shuffle(batch)
                yield batch
                batch = []


def prepare(lab):
    """Match step, original question, correct result and shared update order between branches."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    calls = original_calls(lab, _BLOCKS * BATCH * _MIX['v3'], 1741)
    replay = {'general': islice(_assistant_replay(lab), 9000, None), 'dispatch': _dispatch(lab)}
    reading = {'quartz': _contrast_batches(quartz, lab), 'ropes': _contrast_batches(ropes, lab)}
    count = Counter()
    rng = Random(802)
    with ExitStack() as stack:
        worked = Plan(lab, 'worked', stack)
        assisted = Plan(lab, 'assisted', stack)
        for _ in range(_BLOCKS):
            tasks = list(Counter(_MIX).elements())
            rng.shuffle(tasks)
            for task in tasks:
                index, family = count[task], task
                count[task] += 1
                if task == 'alternative':
                    _, equations, tools = calculation_lessons.paired(index)
                    worked.add('worked', [encode(tokenizer, x) for x in equations], shared=False)
                    assisted.add('calculator', [encode(tokenizer, x) for x in tools], shared=False)
                    continue
                if task in replay:
                    family, rows = next(replay[task])
                elif task == 'v3':
                    rows = [next(calls) for _ in range(BATCH)]
                else:
                    if task == 'fields':
                        cases = required_fields.group(index)
                    elif task in reading:
                        cases = next(reading[task])
                    elif task == 'digits':
                        cases = calculation_lessons.paired(index)[0]
                    else:
                        # Some common worked examples in both arms, disjoint from the paired indices.
                        cases = calculation_lessons.paired(100000 + index)[1]
                    rows = [encode(tokenizer, x) for x in cases]
                if len(rows) != BATCH:
                    raise ValueError('Incomplete study update')
                worked.add(family, rows)
                assisted.add(family, rows)
        for plan in (worked, assisted):
            plan.finish()
    print('Study updates', count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
