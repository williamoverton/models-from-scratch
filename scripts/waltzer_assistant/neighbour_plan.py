"""Swap an unavailable operation for either a topical near miss or an unrelated one.

uv run --locked python scripts/waltzer_assistant/neighbour_plan.py "$lab"
"""

import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from random import Random

from lesson_plan import Plan, encode
from model_tokenizer import Tokenizer
from neighbour_lessons import group
from priority_plan import _replay
from word_boundaries import spaced_row

_REPLAY = {
    'requests': ('varied-words', {'menu', 'fields', 'v3'}),
    'actions': ('uniform-words', {'new_fields', 'removal', 'composed', 'public', 'literal'}),
    'understanding': ('ordinary-words', {'story', 'common', 'ground', 'short', 'chat', 'dialogue', 'bool'}),
    'reason': ('uniform-words', {'digits', 'equation', 'state', 'tracking', 'quantity', 'entailment',
                                'calculator', 'ropes', 'quartz', 'logic', 'sentiment'}),
}
_MIX = {'requests': 30, 'actions': 14, 'understanding': 16, 'reason': 20, 'contrast': 20}


def prepare(lab):
    """Present 4,800 requests each with and without the correct tool. Preserve the replay order."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    rng = Random(178)
    counts = Counter()
    replay = {name: islice(_replay(lab, *source), 600, None) for name, source in _REPLAY.items()}
    index = 0
    with ExitStack() as stack:
        far = Plan(lab, 'distant-words', stack)
        near = Plan(lab, 'neighbour-words', stack)
        for _ in range(80):
            order = list(Counter(_MIX).elements())
            rng.shuffle(order)
            for task in order:
                if task != 'contrast':
                    family, batch = next(replay[task])
                    far.add(family, batch)
                    near.add(family, batch)
                    continue
                arrangement = rng.sample(range(6), 6)
                for hard, plan in ((False, far), (True, near)):
                    examples = group(index, hard=hard)
                    batch = [spaced_row(tokenizer, task, encode(tokenizer, examples[i]), counts)
                             for i in arrangement]
                    plan.add(task, batch, shared=False)
                index += 1
        if near.targets.digest() != far.targets.digest():
            raise ValueError('Changing the substitute operation also changed the answers')
        near.finish()
        far.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    prepare(parser.parse_args().lab)
