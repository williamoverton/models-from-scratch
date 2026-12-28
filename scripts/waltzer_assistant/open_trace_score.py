"""Measure reference-conditioned losses, not sampled success, on the full development split.

uv run --locked python scripts/waltzer_assistant/open_trace_score.py CHECKPOINT ROOT REPORT.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
from open_trace_pack import MIX, encode
from open_trace_train import trace_losses
from shared.precision import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant

REGIONS = ('open', 'thought', 'close', 'first_action', 'action', 'stop', 'turn')


def summarize(rows):
    """Average each region within a decision before giving each decision equal weight."""
    return {'decisions': len(rows), **{k: mean(r[k] for r in rows) for k in REGIONS}}


@torch.inference_mode()
def score(model, tokenizer, case):
    """Keep the answer stop separate from content and the first action token explicit."""
    row, size = encode(tokenizer, case)
    start = row['loss_mask'].index(True) - 1
    tokens = torch.tensor(row['tokens'], device='cuda')
    targets = tokens[1:].clone()
    targets[:start] = -100
    with autocast():
        nll = trace_losses(model, tokens[:-1][None], targets[None], start)
    action = size + 2
    regions = torch.stack((nll[0], nll[1:action - 1].mean(), nll[action - 1], nll[action],
                           nll[action:-1].mean(), nll[-1], nll.mean()))
    if not torch.isfinite(regions).all().item():
        raise FloatingPointError(f'Non-finite reference score: {case["id"]}')
    return {'id': case['id'], 'thought_tokens': size, 'action_tokens': len(nll) - action - 1,
            **dict(zip(REGIONS, regions.tolist(), strict=True))}


def main():
    """Report text and tool decisions separately; never send a reference to free generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    if not args.checkpoint.match('step-*.pt') or args.report.exists():
        parser.error('Choose an immutable step and a new report file')
    model, tokenizer = load_assistant(args.checkpoint.parents[1], args.checkpoint)
    model.eval()
    panels = {name: args.root / f'{name}-dev.jsonl' for name in MIX}
    data = defaultdict(list)
    for name, path in panels.items():
        with path.open() as stream:
            for case in map(json.loads, stream):
                kind = 'call' if 'tool_call' in case['target'] else 'reply'
                data[f'{name}_{kind}'].append(score(model, tokenizer, case))
    summary = {k: summarize(rows) for k, rows in data.items()}
    summary['all'] = summarize([row for rows in data.values() for row in rows])
    report = {'checkpoint': _sha256(args.checkpoint), 'panels': {k: _sha256(p) for k, p in panels.items()},
              'summary': summary, 'rows': data}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x') as out:
        json.dump(report, out)
    print('HELD-OUT', args.report, summary['all'], flush=True)


if __name__ == '__main__':
    main()
