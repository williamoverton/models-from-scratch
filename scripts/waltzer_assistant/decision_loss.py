"""Attribute the first failure of a greedy action separately from loss on its whole gold trace.

uv run --locked python scripts/waltzer_assistant/decision_loss.py "$checkpoint"
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import batched
from pathlib import Path

import torch
from assistant_panels import v3_cases
from external_transfer import menus
from score_assistant import load
from shared.precision import autocast
from tool_calling.batching import IGNORE_TARGET, Record, pack_batch
from tool_calling.framing import format_record
from tool_calling.prepare_data import _sha256
from word_boundaries import spaced_case


def regions(tokens, ids, space):
    """Label decision and payload positions, skipping a standalone wire-format space."""
    start, call = ids['<ASSISTANT>'], ids['<TOOL_CALL>']
    delimiter, stop = ids['<DELIMETER>'], ids['<EXECUTE>']
    state = 'answer'
    for t in tokens:
        if t == start:
            state = 'decision'
            yield 'prompt'
        elif t == call:
            state = 'name_start'
            yield 'decision'
        elif t == delimiter and state.startswith(('name', 'argument')):
            state = 'argument_start'
            yield 'delimiter'
        elif t == stop:
            state = 'answer'
            yield 'execute'
        elif state == 'argument_start' and t == space:
            # Numeric and some quoted payloads do not merge their first byte with the separator.
            yield 'space'
        elif t == ids['<END_OF_DOCUMENT>']:
            yield 'eod'
        else:
            yield state
            state = 'answer' if state == 'decision' else state.removesuffix('_start')


def _panel(model, tokenizer, cases):
    """Quantify positions under the gold prefix. Only the first wrong token is a rollout error."""
    ids = tokenizer.control_token_ids
    space, = tokenizer.encode(' ')
    first_error = Counter()
    groups = defaultdict(Counter)
    items = []
    for case in cases:
        row = format_record(tokenizer, spaced_case(case))
        seq, mask = row['tokens'], row['loss_mask']
        end = seq.index(ids['<EXECUTE>']) + 1
        if len(case['messages']) == 2:
            # A reference proposal has no training target after the call.
            seq, mask = seq[:end], mask[:end]
        labels = [name for name, active in zip(regions(seq, ids, space), mask, strict=True) if active]
        items.append((Record(torch.tensor(seq), torch.tensor(mask), 'action'), labels, sum(mask[:end])))
    items.sort(key=lambda item: len(item[0].tokens))
    for group in batched(items, 8):
        inputs, targets = pack_batch([item[0] for item in group], torch.device('cuda'))
        selected = targets != IGNORE_TARGET
        truth = targets[selected]
        scores = model.scores(inputs, model.hidden(inputs), selected)
        losses = torch.nn.functional.cross_entropy(scores.float(), truth, reduction='none')
        if not torch.isfinite(losses).all().item():
            raise FloatingPointError('Non-finite per-token losses')
        scores[:, ids['<ASSISTANT>']] = -torch.inf
        wrong = (scores.argmax(-1) != truth).tolist()
        nll = losses.tolist()
        offset = 0
        for _, labels, length in group:
            first = None
            for j, label in enumerate(labels):
                bad = wrong[offset + j]
                groups[label].update(count=1, wrong=bad, loss=nll[offset + j])
                if j < length and bad and first is None:
                    first = label
            first_error[first or 'correct'] += 1
            offset += len(labels)
        if offset != len(wrong):
            raise ValueError('Unaligned teacher-forced targets')
    return {'first': first_error, 'regions': groups}


@torch.inference_mode()
def run(checkpoint):
    """V3 includes later turns; the independent API panel covers proposals only."""
    path = checkpoint.with_name(f'decisions-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    lab = checkpoint.parent.parent
    model, tokenizer = load(lab, checkpoint)
    with autocast():
        report = {'sha256': _sha256(checkpoint),
                  'v3': _panel(model, tokenizer, (c for group, _, c in v3_cases() if group == 'v3')),
                  'api': _panel(model, tokenizer, (x for x, _ in menus(lab)))}
    with path.open('x') as f:
        json.dump(report, f)
    print('DECISIONS', path, report['v3']['first'], report['api']['first'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    run(parser.parse_args().checkpoint)
