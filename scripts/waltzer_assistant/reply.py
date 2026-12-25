"""Greedy, read-only Waltzer assistant inference on CUDA. No functions are dispatched.

uv run --locked python scripts/waltzer_assistant/reply.py "$checkpoint" --ask 'What is 5 minus 2?'
uv run --locked python scripts/waltzer_assistant/reply.py "$checkpoint" --spaced < requests.jsonl

One independent JSON object per line: tools (name, description, ordered parameters)
and messages (user/assistant/tool). To provide a result, include the assistant call
and your own tool message. A well-formed proposal is not a guarantee of correctness.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from score_assistant import load
from shared.model import DecodeCache
from shared.precision import autocast
from tool_calling.framing import format_prefix
from word_boundaries import spaced_case


def _proposal(tokenizer, tools, ids, spaced):
    """Decode the model's fields verbatim. Report a malformed call rather than repairing it."""
    delim = tokenizer.control_token_ids['<DELIMETER>']
    fields = [[]]
    for token in ids:
        if token == delim:
            fields.append([])
        elif token in tokenizer.vocabulary:
            fields[-1].append(token)
        else:
            return {'error': 'unexpected control in call'}
    name, *args = [tokenizer.decode(x) for x in fields]
    declared = [t for t in tools if t['name'] == name]
    if len(declared) != 1 or len(declared[0]['parameters']) != len(args):
        return {'error': 'unknown tool or wrong argument count', 'raw': tokenizer.decode(ids)}
    if spaced:
        if not all(a.startswith(' ') for a in args):
            return {'error': 'missing argument boundary', 'raw': tokenizer.decode(ids)}
        args = [a[1:] for a in args]
    return {'role': 'assistant', 'tool_call': {'name': name, 'arguments': args}}


@torch.inference_mode()
def reply(model, tokenizer, request, *, spaced, limit=128):
    """Generate one complete turn, using only the submitted prefix and previous predictions."""
    request = spaced_case(request) if spaced else request
    prefix = format_prefix(tokenizer, request)
    budget = min(limit, model.embeddings.context_length + 1 - len(prefix))
    if budget < 1:
        raise ValueError('No room to generate in this context')
    ids = torch.tensor([prefix], dtype=torch.long, device='cuda')
    position = ids.new_full((1,), len(prefix))
    controls = tokenizer.control_token_ids
    call = controls['<TOOL_CALL>']
    end = controls['<END_OF_DOCUMENT>']
    execute = controls['<EXECUTE>']
    cache = DecodeCache()
    output = []
    with autocast():
        logits = model.prefill(ids, cache)
        for i in range(budget):
            # The host already opened this assistant turn. Do not constrain tool or answer content.
            finite = torch.isfinite(logits).all()
            logits[:, controls['<ASSISTANT>']] = -torch.inf
            winner = logits.argmax(-1, keepdim=True).masked_fill(~finite, -1)
            token = winner.item()
            if token == -1:
                raise FloatingPointError('Non-finite reply logits')
            if token == execute and output[:1] == [call]:
                return _proposal(tokenizer, request['tools'], output[1:], spaced)
            if token == end and all(t in tokenizer.vocabulary for t in output):
                return {'role': 'assistant', 'content': tokenizer.decode(output)}
            if token not in tokenizer.vocabulary and not (
                (token == call and not output) or (token == controls['<DELIMETER>'] and output[:1] == [call])
            ):
                return {'error': 'unexpected control', 'raw': tokenizer.decode([*output, token])}
            output.append(token)
            if i + 1 < budget:
                logits = model.forward_graph_token(winner, cache, position)
                position.add_(1)
    return {'error': 'incomplete turn at token limit', 'raw': tokenizer.decode(output)}


def main():
    """Keep one checkpoint loaded for independent JSON-lines requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--ask', help='Single text request instead of JSON lines on stdin')
    parser.add_argument('--spaced', action='store_true', help='Use the word-boundary training protocol')
    parser.add_argument('--limit', type=int, default=128)
    args = parser.parse_args()
    model, tokenizer = load(args.checkpoint.parent.parent, args.checkpoint)
    if args.ask is not None:
        requests = [{'tools': [], 'messages': [{'role': 'user', 'content': args.ask}]}]
    else:
        requests = (json.loads(line) for line in sys.stdin if line.strip())
    for request in requests:
        response = reply(model, tokenizer, request, spaced=args.spaced, limit=args.limit)
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
