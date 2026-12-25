"""Mix grounded everyday questions into a general assistant curriculum.

uv run --locked python scripts/waltzer_assistant/ordinary_plan.py "$lab"
Produces an already word-aligned plan, using the same six-example update size.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

from binding_plan import _first_action, _view
from lesson_plan import BATCH, Plan, _general, encode, original_calls
from model_tokenizer import Tokenizer
from ordinary_lessons import pool, presentations
from priority_plan import _replay
from word_boundaries import spaced_row

_BLOCKS = 180
_MIX = {'story': 20, 'common': 10, 'v3': 15, 'bind': 15, 'dispatch': 12, 'study': 10, 'skills': 8, 'general': 10}
_REPLAY = {
    'dispatch': ('dispatch-words', {'public', 'removal', 'composed', 'literal'}),
    'study': ('assisted-words', {'fields', 'calculator', 'digits', 'equation', 'ropes', 'quartz'}),
    'skills': ('transfer-words', {'sentiment', 'entailment', 'logic', 'state', 'quantity', 'tracking'}),
}


def _actions(rows, ids):
    """Draw fresh requests from the entire v3 training split, with field order changed in place."""
    rng = Random(935)
    for row in rows:
        action = _first_action(row, ids)
        if not action:
            continue
        style = 'menu' if len(action[-1]) == 1 else 'fields'
        width = rng.randint(2, min(5, len(action[1]) + 1))
        render = _view(action, width, style, ids, rng)
        yield render(False)


def prepare(lab):
    """Keep realistic conversations, proposal-only work and unassisted language in the same run."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    examples = pool(lab / 'external')
    streams = {k: presentations(rows, 36) for k, rows in examples.items()}
    replay = {k: islice(_replay(lab, *args), 2250, None) for k, args in _REPLAY.items()}
    general = _general(lab, tokenizer, skip=160)
    source = original_calls(lab, 60000, 935)
    full = list(islice(source, _BLOCKS * BATCH * _MIX['v3']))
    actions = _actions(source, tokenizer.control_token_ids)
    rng = Random(768)
    stats = Counter()
    counts = Counter()
    with ExitStack() as stack:
        plan = Plan(lab, 'ordinary-words', stack)
        for _ in range(_BLOCKS):
            tasks = list(Counter(_MIX).elements())
            rng.shuffle(tasks)
            for task in tasks:
                family = task
                if task in replay:
                    family, batch = next(replay[task])
                else:
                    if task in streams:
                        cases = [next(streams[task]) for _ in range(BATCH)]
                        rng.shuffle(cases)
                        counts.update(case['execution']['task_id'] for case in cases)
                        rows = [encode(tokenizer, case) for case in cases]
                    elif task == 'general':
                        family, rows = next(general)
                    elif task == 'bind':
                        rows = [next(actions) for _ in range(BATCH)]
                    else:
                        rows = [full.pop() for _ in range(BATCH)]
                    batch = [spaced_row(tokenizer, family, r, stats) for r in rows]
                plan.add(family, batch)
        plan.finish()
    print('Eligible', {k: len(v) for k, v in examples.items()}, 'used', counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
