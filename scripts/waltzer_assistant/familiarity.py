"""Locate where tool discrimination breaks between familiar schemas and withheld services.

uv run --locked python scripts/waltzer_assistant/familiarity.py "$checkpoint"
This is a first-token diagnostic, not an exact call or an end-to-end score.
"""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from random import Random

import torch
from call_confidence import _decision
from neighbour_lessons import group
from score_assistant import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def examples():
    """Draw 16 new records per training service and change only one cue at a time."""
    rng = Random(14561)
    for index in range(1600, 1728):
        for present, absent in batched(group(index, hard=True), 2, strict=True):
            # Keep the same handle in the same slot, even when only its description changes.
            names = rng.sample(('op_luna', 'op_haven', 'op_frost', 'op_ruby', 'op_cider', 'op_stone'),
                               len(present['tools']))
            for case in (present, absent):
                prompt = case['messages'][0]
                catalog = case['tools']
                changed = [{**tool, 'name': name} for name, tool in zip(names, catalog, strict=True)]
                yield {'original': {'tools': catalog, 'messages': [prompt]},
                       'renamed': {'tools': changed, 'messages': [prompt]}}


@torch.inference_mode()
def evaluate(checkpoint):
    """Record matched call and no-call preferences, never feed a tool result or tune a threshold."""
    path = checkpoint.with_name(f'familiarity-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable checkpoint')
    model, tokenizer = load_assistant(checkpoint.parent.parent, checkpoint)
    cases = list(examples())
    report = {'sha256': _sha256(checkpoint)}
    with autocast():
        for condition in ('original', 'renamed'):
            scores = _decision(model, tokenizer, [row[condition] for row in cases])
            pairs = list(batched(scores, 2, strict=True))
            report[condition] = pairs
            print(condition, Counter((pos[0] > 0, neg[0] > 0) for pos, neg in pairs))
    with path.open('x') as out:
        json.dump(report, out, allow_nan=False)
    print('FAMILIAR', path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    evaluate(parser.parse_args().checkpoint)
