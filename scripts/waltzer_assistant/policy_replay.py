"""Alternate two views of a service decision with two previously supervised examples."""

import json
from collections.abc import Iterator
from pathlib import Path
from random import Random

import focus_services
from cf_plan import _check_replay, _key, completion, lesson, prefix
from distill_data import MAX_LENGTH
from focus_binding import reorder
from focus_panel import check_group
from focus_plan import replay
from lesson_plan import BATCH

SOURCES = ('route-shuffle', 'focus-tool-direct')
CONTRASTS = (('call', 'ask'), ('detail', 'known'), ('follow', 'ask'),
             ('call', 'result'), ('detail', 'known'), ('call', 'unavailable'))


def _review(lab, tokenizer, excluded, name, blocks):
    """Take one intact six-row batch per equal slice of the original shuffled schedule."""
    counts = json.loads((lab / f'{name}.json').read_bytes())['counts']
    total = sum(c['updates'] for c in counts.values())
    if blocks > total:
        raise ValueError(f'Not enough {name} batches for {blocks} blocks')
    source = replay(lab, tokenizer, excluded, name, 0, total)
    block = 0
    for position, (_, rows) in enumerate(source):
        if position < block * total // blocks or max(len(r['tokens']) for r in rows) > MAX_LENGTH:
            continue
        if len(rows) != BATCH:
            raise ValueError(f'Incomplete {name} batch {position}')
        for row in rows:
            tokens, mask = row['tokens'], row['loss_mask']
            if len(tokens) != len(mask) or not any(mask[1:]) or min(tokens) < 0:
                raise ValueError(f'Invalid {name} lesson at batch {position}')
        yield from rows
        block += 1
        if block == blocks:
            return
    raise ValueError(f'Not enough complete {name} batches fit {MAX_LENGTH} tokens')


def _pairs(tokenizer, excluded, blocks):
    """Keep the menu fixed within a contrast, including calls in the supplied history."""
    rng = Random(26012)
    index = 120000
    labels = {}
    size = max(tokenizer.control_token_ids.values()) + 1
    for _ in range(blocks):
        schedule = list(CONTRASTS) * 2
        rng.shuffle(schedule)
        for positive, negative in schedule:
            # Follow-up, result and unavailable are sampled branches, not in every group.
            for _ in range(100):
                group = focus_services.group('train', index)
                index += 1
                tasks = {case['task'] for case in group}
                if positive in tasks and negative in tasks:
                    break
            else:
                raise ValueError(f'No service group contains {positive} and {negative}')
            menu, fields = rng.randrange(2), rng.randrange(2)
            group = [reorder(case, menu, fields) for case in group]
            check_group(tokenizer, group, ())
            cases = {case['task']: case for case in group}
            # Match the user's exact fallback instruction, or the pre-result history including clarification.
            if negative == 'unavailable':
                cases['call'] = {**cases['call'], 'messages': cases[negative]['messages']}
            elif negative == 'result':
                history = cases[negative]['messages']
                cases['call'] = {**cases['call'], 'messages': history[:-2], 'target': history[-2]}
            rows = []
            for task in (positive, negative):
                case = cases[task]
                prompt = prefix(tokenizer, case)
                answer = completion(tokenizer, case['target'])
                if labels.setdefault(_key(prompt), answer) != answer:
                    raise ValueError(f'Conflicting labels for {case["pair"]}')
                length = len(prompt) + len(answer)
                if length > MAX_LENGTH:
                    raise ValueError(f'{case["pair"]} {task}: {length} tokens exceeds {MAX_LENGTH}')
                rows.append(lesson(prompt, answer))
            # Check every assistant prefix, not just the final action of a follow-up.
            _check_replay(tokenizer, rows, excluded, size)
            yield rows


def batches(lab: Path, tokenizer, excluded: set[bytes], steps: int) -> Iterator[list[dict]]:
    """Split each 24-update block between service contrasts and matched two-source review."""
    if steps <= 0 or steps % 24:
        raise ValueError('Prepare a positive multiple of 24 policy updates')
    reviews = [_review(lab, tokenizer, excluded, name, steps // 12) for name in SOURCES]
    for pair in _pairs(tokenizer, excluded, steps // 24):
        yield pair
        yield [next(source) for source in reviews]
