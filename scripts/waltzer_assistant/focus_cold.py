"""Choose a strategy *before* seeing the teacher's writing style, not after fitting it.

uv run --locked python scripts/waltzer_assistant/focus_cold.py "$checkpoint"
Train focus-teacher and focus-cold from that same parent using posttrain.py.
"""

import argparse
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import batched
from pathlib import Path
from time import monotonic

import focus_opinions
import focus_recall
from cf_plan import _key, prefix
from focus_formats import _motion
from focus_panel import held_out
from focus_plan import replay
from focus_strategy import _label, alternatives
from lesson_plan import Plan
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _groups():
    """Reconstruct just the new prompts in the fixed teacher plan, never its review rows."""
    for index in range(900):
        yield 'opinions', focus_opinions.group(index, varied=True)
        yield 'recall', focus_recall.group(index, varied=True)
        for i in (index * 2, index * 2 + 1):
            yield 'motion', _motion(i, varied=True, mix=False)


def collect(model, tokenizer, held, stats):
    """Bucket similar lengths together. The question hash restores original training order."""
    lessons = {}
    for block, groups in enumerate(batched(_groups(), 36, strict=True), 1):
        rows = [(len(prefix(tokenizer, case)), family, group, case) for family, group in groups for case in group]
        rows.sort(key=lambda row: row[0])
        for batch in batched(rows, 36, strict=True):
            choices = alternatives(model, tokenizer, [r[-1] for r in batch])
            for (_, family, group, case), (prompt, direct, think) in zip(batch, choices, strict=True):
                key = _key(prompt)
                if key in held or key in lessons:
                    raise ValueError(f'Reserved or duplicate cold prompt in {case["pair"]}')
                counts = stats[family + ':' + case['task']]
                lessons[key] = _label(tokenizer, group, case, prompt, direct, think, counts, [])
        if block == 1 or block % 20 == 0:
            print('COLD', block, sum(stats.values(), Counter()), flush=True)
    return lessons


def prepare(checkpoint):
    """Only substitute an operation when the two model-generated answers justify it."""
    if checkpoint.name == 'latest.pt':
        raise ValueError('Use the teacher study’s frozen starting checkpoint')
    lab = checkpoint.parents[1]
    model, tokenizer = load_assistant(lab, checkpoint)
    held = held_out(lab)
    start = monotonic()
    stats = defaultdict(Counter)
    lessons = collect(model, tokenizer, held, stats)
    source = replay(lab, tokenizer, held, 'focus-teacher', 0, 6000)
    with ExitStack() as stack:
        plan = Plan(lab, 'focus-cold', stack)
        for name, batch in source:
            if name.startswith('review_'):
                plan.add(name, batch)
                continue
            selected = []
            for row in batch:
                prompt = row['tokens'][:row['loss_mask'].index(True)]
                manual, empirical = lessons.pop(_key(prompt))
                if row != manual:
                    raise ValueError('The manual lesson no longer matches its grading key')
                selected.append(empirical)
            plan.add(name, selected, shared=False)
        if lessons:
            raise ValueError('Teacher plan omitted mined training problems')
        plan.finish()
    summary = {'parent': _sha256(checkpoint), 'manual': _sha256(lab / 'focus-teacher.jsonl'),
               'empirical': _sha256(plan.path), 'by_task': stats, 'total': sum(stats.values(), Counter()),
               'seconds': monotonic() - start}
    with (lab / 'focus-cold-decisions.json').open('x') as stream:
        json.dump(summary, stream, indent=2)
    print('COLD READY', summary['total'], summary['seconds'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    prepare(parser.parse_args().checkpoint)
