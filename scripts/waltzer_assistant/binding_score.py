"""Evaluate all four orderings on distinct multi-field requests, without using a tool.

uv run --locked python scripts/waltzer_assistant/binding_score.py "$checkpoint" --spaced
"""

import argparse
import json
from collections import Counter
from itertools import batched, product
from pathlib import Path

import torch
from assistant_panels import v3_cases
from score_assistant import call_scores
from shared.precision import autocast
from tool_calling.framing import spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant


def _quartets(spaced):
    """An irrelevant catalog permutation should preserve the call. A field reversal must change its values."""
    for group, index, case in v3_cases():
        if group != 'v3':
            continue
        user, first = case['messages'][:2]
        call = first['tool_call']
        values = call['arguments']
        decl = next(t for t in case['tools'] if t['name'] == call['name'])
        if len(values) <= 1 or len(set(values)) != len(values) or len(case['tools']) < 2:
            continue
        if len(set(decl['parameters'])) != len(values):
            raise ValueError('Ambiguous or mismatched argument fields')
        requests = []
        for menus, fields in product((False, True), repeat=2):
            # Reverse every declaration, not just the right one: no clue as to the target.
            tools, ordered = case['tools'], values
            if fields:
                tools = [{**tool, 'parameters': tool['parameters'][::-1]} for tool in tools]
                ordered = values[::-1]
            proposal = {**first, 'tool_call': {**call, 'arguments': ordered}}
            altered = {'tools': tools[::-1] if menus else tools, 'messages': [user, proposal]}
            requests.append(spaced_case(altered) if spaced else altered)
        yield index, requests


@torch.inference_mode()
def run(checkpoint, spaced):
    """A paired success requires the full name and all values through EXECUTE in each layout."""
    path = checkpoint.with_name(f'binding-{checkpoint.stem}.json')
    if path.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct frozen checkpoint')
    model, tokenizer = load_assistant(checkpoint.parent.parent, checkpoint)
    quartets = list(_quartets(spaced))
    with autocast():
        scores = call_scores(model, tokenizer, [c for _, four in quartets for c in four])
    rows = []
    for (index, _), variants in zip(quartets, batched(scores, 4, strict=True), strict=True):
        exact = [v['call_exact'] for v in variants]
        rows.append({'index': index, 'scores': variants, 'ordinary': exact[0], 'fields': exact[1],
                     'both_fields': exact[0] and exact[1], 'both_menus': exact[0] and exact[2],
                     'names_all': all(r['name_exact'] for r in variants),
                     'args_all': all(r['arguments_given_name'] for r in variants), 'all': all(exact)})
    with path.open('x') as f:
        json.dump({'sha256': _sha256(checkpoint), 'spaced': spaced, 'rows': rows}, f)
    counts = Counter(k for r in rows for k, v in r.items() if v is True)
    print('BINDING', path, len(rows), dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--spaced', action='store_true')
    args = parser.parse_args()
    run(args.checkpoint, args.spaced)
