"""Greedy, read-only Waltzer assistant inference on CUDA. No functions are dispatched.

uv run --locked python scripts/waltzer_assistant/reply.py "$checkpoint" --ask 'What is 5 minus 2?'
uv run --locked python scripts/waltzer_assistant/reply.py "$checkpoint" --spaced < requests.jsonl

One independent JSON object per line: tools (name, description, ordered parameters)
and messages (user/assistant/tool). To provide a result, include the assistant call
and your own tool message. A well-formed proposal is not a guarantee of correctness.
THINK checkpoints use word boundaries automatically and return only the final turn.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from shared.model import DecodeCache
from shared.precision import autocast
from tool_calling.framing import format_prefix, spaced_case
from tool_calling.tool_base import load_assistant
from tool_calling.turn import Turn, mask_runtime_tokens


@torch.inference_mode()
def reply(model, tokenizer, request, *, spaced, limit=128):
    """Generate one complete turn, using only the submitted prefix and previous predictions."""
    spaced = spaced or '<THINK>' in tokenizer.control_token_ids
    request = spaced_case(request) if spaced else request
    prefix = format_prefix(tokenizer, request)
    budget = min(limit, model.embeddings.context_length + 1 - len(prefix))
    if budget < 1:
        raise ValueError('No room to generate in this context')
    ids = torch.tensor([prefix], dtype=torch.long, device='cuda')
    position = ids.new_full((1,), len(prefix))
    turn = Turn(tokenizer, request['tools'], spaced=spaced)
    cache = DecodeCache()
    with autocast():
        logits = model.prefill(ids, cache)
        for i in range(budget):
            finite = torch.isfinite(logits).all()
            mask_runtime_tokens(logits, turn.controls)
            winner = logits.argmax(-1, keepdim=True).masked_fill(~finite, -1)
            token = winner.item()
            if token == -1:
                raise FloatingPointError('Non-finite reply logits')
            turn.accept(token)
            if turn.response is not None:
                return turn.response
            if i + 1 < budget:
                logits = model.forward_graph_token(winner, cache, position)
                position.add_(1)
    return turn.fail('incomplete turn at token limit')


def main():
    """Keep one checkpoint loaded for independent JSON-lines requests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--ask', help='Single text request instead of JSON lines on stdin')
    parser.add_argument('--spaced', action='store_true', help='Use the word-boundary training protocol')
    parser.add_argument('--limit', type=int, default=128)
    args = parser.parse_args()
    model, tokenizer = load_assistant(args.checkpoint.parent.parent, args.checkpoint)
    if args.ask is not None:
        requests = [{'tools': [], 'messages': [{'role': 'user', 'content': args.ask}]}]
    else:
        requests = (json.loads(line) for line in sys.stdin if line.strip())
    for request in requests:
        response = reply(model, tokenizer, request, spaced=args.spaced, limit=args.limit)
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
