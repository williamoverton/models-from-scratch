"""Train tool use conditionally on which operations the user actually supplied.

uv run --locked python scripts/waltzer_assistant/dispatch_plan.py "$lab"
uv run --locked python scripts/waltzer_assistant/word_boundaries.py "$lab" dispatch dispatch-words
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

import availability_lessons
import composed_lessons
import literal_lessons
from availability_pairs import contrasts, public_requests, single_requests
from binding_plan import _assistant_replay
from lesson_plan import BATCH, Plan, encode, original_calls
from model_tokenizer import Tokenizer

_BLOCKS = 200
_SCHEDULE = {'v3': 18, 'removal': 15, 'public': 6, 'composed': 12, 'literal': 10, 'availability': 5, 'replay': 34}
_GENERATORS = {'composed': composed_lessons.group, 'literal': literal_lessons.group,
               'availability': availability_lessons.group}


def prepare(lab):
    """Balance actual calls with the same requests to catalogs lacking a matching tool."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    public = list(public_requests(lab))
    source = original_calls(lab, 52000, 1812)
    full = list(islice(source, _BLOCKS * BATCH * _SCHEDULE['v3']))
    distinct = list(single_requests(tokenizer, source))
    print('Eligibility', len(public), 'consumer queries,', len(distinct), 'v3 single actions', flush=True)
    groups = {'removal': contrasts(tokenizer, distinct, 151), 'public': contrasts(tokenizer, public, 152)}
    # Avoid duplicating the catalog interventions; keep counts, dialogue, reviews and grounded reading.
    replay = ((k, b) for k, b in _assistant_replay(lab) if k not in ('availability', 'ordered', 'lookup', 'decline'))
    rng = Random(415)
    count = Counter()
    with ExitStack() as stack:
        plan = Plan(lab, 'dispatch', stack)
        for _ in range(_BLOCKS):
            tasks = list(Counter(_SCHEDULE).elements())
            rng.shuffle(tasks)
            for task in tasks:
                family = task
                if task == 'replay':
                    family, batch = next(replay)
                elif task == 'v3':
                    batch = [full.pop() for _ in range(BATCH)]
                elif task in groups:
                    batch = next(groups[task])
                else:
                    cases = _GENERATORS[task](10000 + count[task])
                    rng.shuffle(cases)
                    batch = [encode(tokenizer, x) for x in cases]
                if len(batch) != BATCH:
                    raise ValueError('Incomplete update')
                plan.add(family, batch)
                count[task] += 1
        plan.finish()
    print('Updates', count)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
