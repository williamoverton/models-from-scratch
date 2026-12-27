"""Does learning to open THINK on conversations spill over into short questions or menus?

uv run --locked python scripts/waltzer_assistant/conversation_openings.py \
    "$old_lab" "$course/dev.jsonl" "$course/openings.json" "$parent" "$student"
"""

import argparse
import json
from collections import defaultdict
from itertools import batched
from pathlib import Path

import torch
from cf_plan import prefix
from conversation_retention import cases
from shared.precision import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant
from torch.nn.utils.rnn import pad_sequence


def prompts(lab, requests):
    """Use the real messages and menu only. There are no answer labels in these inputs."""
    with requests.open() as stream:
        for case in map(json.loads, stream):
            yield 'followup' if len(case['messages']) > 1 else 'initial', case['messages'], []
    for i, task, user, tools, _ in cases(lab):
        if i >= 32:
            break
        yield task, [user], tools


@torch.inference_mode()
def openings(checkpoint, rows):
    """Report unpenalized probability and top choice, not complete response accuracy."""
    model, tokenizer = load_assistant(checkpoint.parents[1], checkpoint)
    ordinary = len(tokenizer.vocabulary)
    think = tokenizer.control_token_ids['<THINK>']
    call = tokenizer.control_token_ids['<TOOL_CALL>']
    encoded = [(name, bool(tools), torch.tensor(prefix(tokenizer, {'messages': messages, 'tools': tools})))
               for name, messages, tools in rows]
    encoded.sort(key=lambda r: len(r[2]))
    results = defaultdict(list)
    with autocast():
        for batch in batched(encoded, 8):
            tokens = [t for _, _, t in batch]
            ids = pad_sequence(tokens, batch_first=True).cuda()
            row = torch.arange(len(batch), device='cuda')
            end = torch.tensor([len(t) - 1 for t in tokens], device='cuda')
            scores = model.scores(ids, model.hidden(ids), (row, end))
            # At the opening only text, THINK and (when offered tools) a call are legal.
            allowed = scores[:, [think, call]]
            allowed[:, 1].masked_fill_(torch.tensor([not tools for _, tools, _ in batch], device='cuda'), -torch.inf)
            text = scores[:, :ordinary]
            norm = torch.logaddexp(text.logsumexp(1), allowed.logsumexp(1))
            probabilities = (allowed - norm[:, None]).exp()
            winner = torch.cat((text.amax(1, keepdim=True), allowed), 1).argmax(1)
            for (name, _, _), values, category in zip(batch, probabilities.tolist(), winner.tolist(), strict=True):
                results[name].append((*values, category))
    summary = {k: {'n': len(v), 'think': sum(r[0] for r in v) / len(v), 'call': sum(r[1] for r in v) / len(v),
                   'top_think': sum(r[2] == 1 for r in v), 'top_call': sum(r[2] == 2 for r in v)}
               for k, v in results.items()}
    print('OPENINGS', checkpoint, {k: (v['top_think'], v['top_call']) for k, v in summary.items()}, flush=True)
    return {'path': str(checkpoint), 'sha256': _sha256(checkpoint), 'summary': summary}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old_lab', type=Path)
    parser.add_argument('requests', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('checkpoints', type=Path, nargs='+')
    args = parser.parse_args()
    if args.output.exists() or any(p.name == 'latest.pt' for p in args.checkpoints):
        parser.error('Choose a new report and frozen checkpoints')
    panel = list(prompts(args.old_lab, args.requests))
    results = [openings(p, panel) for p in args.checkpoints]
    with args.output.open('x') as out:
        json.dump({'requests': _sha256(args.requests), 'models': results}, out, allow_nan=False, indent=2)
