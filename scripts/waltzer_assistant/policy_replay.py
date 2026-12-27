"""Rehearse existing training data alongside live teacher feedback. No tool runs."""

import json
from random import Random

from distill_data import MAX_LENGTH
from focus_plan import replay

SOURCES = ('route-shuffle', 'focus-tool-direct')


def _rows(lab, tokenizer, held, name):
    """Reshuffle the eligible part of each frozen training plan after a full pass."""
    counts = json.loads((lab / f'{name}.json').read_bytes())['counts']
    total = sum(c['updates'] for c in counts.values())
    pool = []
    for family, rows in replay(lab, tokenizer, held, name, 0, total):
        # These archived directories contain contradictory timetables and ambiguous requests.
        if family.replace('review_', '') in {'service', 'services', 'route_services'}:
            continue
        for row in rows:
            tokens = row['tokens']
            if len(tokens) > MAX_LENGTH:
                continue
            # Only rehearse a literal fallback when the request actually specifies it.
            start = row['loss_mask'].index(True)
            if 'UNAVAILABLE' in tokenizer.decode(tokens[start:]) and 'UNAVAILABLE' not in tokenizer.decode(tokens[:start]):
                continue
            pool.append(row)
    if not pool:
        raise ValueError(f'No eligible rehearsal in {name}')
    rng = Random(name)
    while True:
        rng.shuffle(pool)
        yield from pool


def batches(lab, tokenizer, held):
    """Use one earlier routing example and one parent-plan example per update."""
    earlier, parent = (_rows(lab, tokenizer, held, name) for name in SOURCES)
    while True:
        yield [next(earlier), next(parent)]
