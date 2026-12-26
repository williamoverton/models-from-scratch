"""Do first-token scores respond to the right tool disappearing? Offline only.

uv run --locked python scripts/waltzer_assistant/call_confidence.py "$checkpoint"
Never change decoding, choose a threshold or execute a function here.
"""

import argparse
import json
from itertools import batched
from pathlib import Path

import torch
from external_transfer import menus
from neighbour_panel import cases
from score_assistant import autocast
from tool_calling.framing import format_prefix, spaced_case
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant
from torch.nn.utils.rnn import pad_sequence


def _decision(model, tokenizer, requests):
    """Return call vs runner-up margin and call vs combined non-call log odds per prefix."""
    call = tokenizer.control_token_ids['<TOOL_CALL>']
    prefixes = [format_prefix(tokenizer, spaced_case({**c, 'messages': c['messages'][:1]})) for c in requests]
    result = [None] * len(prefixes)
    for indices in batched(sorted(range(len(prefixes)), key=lambda i: len(prefixes[i])), 24):
        batch = [torch.tensor(prefixes[i]) for i in indices]
        tokens = pad_sequence(batch, batch_first=True).to('cuda')
        rows = torch.arange(len(batch), device='cuda')
        ends = torch.tensor([len(x) - 1 for x in batch], device='cuda')
        scores = model.scores(tokens, model.hidden(tokens), (rows, ends)).float()
        value = scores[:, call].clone()
        scores[:, call] = -torch.inf
        margins = torch.stack((value - scores.amax(1), value - scores.logsumexp(1)), dim=1)
        for i, pair in zip(indices, margins.tolist(), strict=True):
            result[i] = pair
    return result


@torch.inference_mode()
def evaluate(checkpoint):
    """Compare the same request with identical distractors. Keep role markers in the alternative set."""
    lab = checkpoint.parents[1]
    output = checkpoint.with_name(f'confidence-{checkpoint.stem}.json')
    if output.exists() or checkpoint.name == 'latest.pt':
        raise ValueError('Use a distinct immutable snapshot')
    model, tokenizer = load_assistant(lab, checkpoint)
    api, absent = zip(*menus(lab), strict=True)
    offered, near, far = zip(*cases(), strict=True)
    report = {'sha256': _sha256(checkpoint)}
    with autocast():
        for label, examples in (('api', api), ('absent', absent), ('offered', offered), ('near', near), ('far', far)):
            report[label] = _decision(model, tokenizer, examples)
    with output.open('x') as stream:
        json.dump(report, stream, allow_nan=False)
    for valid, missing in (('api', 'absent'), ('offered', 'near'), ('offered', 'far')):
        pairs = zip(report[valid], report[missing], strict=True)
        higher = sum(a[1] > b[1] for a, b in pairs)
        print('CONFIDENCE', checkpoint, missing, higher, '/', len(report[valid]), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    evaluate(parser.parse_args().checkpoint)
