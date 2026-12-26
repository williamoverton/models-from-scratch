"""Freeze equal-update question plans. Train with posttrain.py on a copy.

uv run --locked python scripts/waltzer_assistant/focus_plan.py "$fork"
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from random import Random

import focus_language
import focus_people
import focus_services
import focus_text
from cf_plan import _check_replay
from cf_route import _batch
from focus_panel import check_group, held_out, triples
from lesson_plan import BATCH, Plan
from model_tokenizer import Tokenizer
from tool_calling.prepare_data import _sha256

QUESTIONS = ('people', 'language', 'text')
NUMBERS = triples('train')


def scene(family, index, *, natural=True):
    """Deterministically pair both surface forms with the same operands and answers."""
    if family == 'services':
        return focus_services.group('train', index)
    if family == 'text':
        return focus_text.group('train', index)
    numbers = Random(f'quantities:{index}').choice(NUMBERS)
    if family == 'people':
        return focus_people.group('train', index, numbers)
    if family == 'language':
        return focus_language.group('train', index, numbers, natural=natural)
    raise ValueError(family)


def replay(lab, tokenizer, held, name, offset, count):
    """Return an identified slice of the original assistant's plan, including its exact masks."""
    source = lab / f'{name}.jsonl'
    info = json.loads(source.with_suffix('.json').read_bytes())
    if _sha256(source) != info['sha256'] or _sha256(lab / 'base/tokenizer.json') != info['tokenizer']:
        raise ValueError(f'Changed replay: {name}')
    with source.open() as stream:
        for _ in range(offset):
            next(stream)
        for _ in range(count):
            kind, rows = json.loads(next(stream))
            _check_replay(tokenizer, rows, held, max(tokenizer.control_token_ids.values()) + 1)
            yield kind, rows


def shuffled(groups, rng):
    """Separate siblings across six updates, identically in every treatment."""
    for start in range(0, len(groups), BATCH):
        columns = [rng.sample(rows, BATCH) for rows in groups[start:start + BATCH]]
        yield from zip(*columns, strict=True)


def _variants(family, index):
    """Expose one question per context, all six, or all six with simpler numeric prose."""
    common = scene(family, index)
    plain = scene(family, index, natural=False) if family == 'language' else common
    for row, other in zip(common, plain, strict=True):
        if row['target'] != other['target'] or row.get('plan') != other.get('plan'):
            raise ValueError('Paraphrase changed the answer or calculation')
    # Independent contexts preserve task, domain and user-turn schedules, not the exact numbers.
    offset = Random(f'single:{index}').randrange(BATCH)
    single = [scene(family, index + ((i + offset) % BATCH) * 60000)[i] for i in range(BATCH)]
    return single, common, plain


def questions(lab):
    """Use 40% matched rehearsal, 60% question practice. No repeated epoch."""
    tokenizer = Tokenizer.load(lab / 'base/tokenizer.json')
    held = held_out(lab)
    old = replay(lab, tokenizer, held, 'broad-direct', 15800, 960)
    recent = replay(lab, tokenizer, held, 'route-shuffle', 0, 960)
    names = ('focus-one', 'focus-many', 'focus-simple')
    seen = [{} for _ in names]
    numbers = set(NUMBERS)
    rng = Random(1717)
    with ExitStack() as stack:
        plans = [Plan(lab, name, stack) for name in names]
        for block in range(80):
            schedule = []
            for family in QUESTIONS:
                groups = [[] for _ in names]
                for i in range(block * 12, block * 12 + 12):
                    single, common, plain = _variants(family, i)
                    check_group(tokenizer, common, numbers)
                    for col, labels, rows in zip(groups, seen, (single, common, plain), strict=True):
                        col.append(_batch(tokenizer, rows, held, labels)[1])
                streams = [shuffled(g, Random(f'rebatch:{family}:{block}')) for g in groups]
                schedule.extend((family, batches) for batches in zip(*streams, strict=True))
            for source in (old, recent):
                for _ in range(12):
                    kind, rows = next(source)
                    schedule.append(('review_' + kind, [rows] * len(plans)))
            rng.shuffle(schedule)
            for kind, draws in schedule:
                for plan, rows in zip(plans, draws, strict=True):
                    plan.add(kind, rows, shared=kind.startswith('review_'))
        if plans[1].targets.digest() != plans[2].targets.digest():
            raise ValueError('Surface arms have different target tokens')
        for plan, labels in zip(plans, seen, strict=True):
            plan.finish()
            print('QUESTIONS', plan.path.stem, len(labels), 'unique new training prompts', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    questions(parser.parse_args().lab)
