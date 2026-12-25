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


MAX_PLAN = 24


def mask_runtime_tokens(logits, controls):
    """The host opens the turn. Spare vocabulary rows are never actions."""
    logits[:, controls['<ASSISTANT>']] = -torch.inf
    if '<RESERVED_00>' in controls:
        logits[:, controls['<RESERVED_00>']:] = -torch.inf


class Turn:
    """Read one optional bounded operation followed by one answer or tool proposal."""

    def __init__(self, tokenizer, tools, *, spaced):
        self.tokenizer = tokenizer
        self.controls = tokenizer.control_token_ids
        self.tools = tools
        self.spaced = spaced
        self.tokens = []
        self.planning = False
        self.visible_start = 0
        self.response = None

    @property
    def called(self):
        """Count a call attempt even if the proposed name or arguments are invalid."""
        return (len(self.tokens) > self.visible_start and
                self.tokens[self.visible_start] == self.controls['<TOOL_CALL>'])

    def fail(self, message):
        """Do not return an unfinished operation as answer text, even on errors."""
        self.response = {'error': message}
        if '<THINK>' not in self.controls:
            self.response['raw'] = self.tokenizer.decode(self.tokens)

    def accept(self, token):
        """Include the sampled stop or first invalid marker in the trajectory."""
        ids = self.controls
        self.tokens.append(token)
        if len(self.tokens) == 1 and token == ids.get('<THINK>'):
            self.planning = True
        elif self.planning:
            if token == ids['<END_THINK>'] and len(self.tokens) > 2:
                self.visible_start = len(self.tokens)
                self.planning = False
            elif token not in self.tokenizer.vocabulary or len(self.tokens) > MAX_PLAN + 1:
                self.fail('invalid or overlong operation')
        elif token == ids['<EXECUTE>'] and self.called:
            fields = self.tokens[self.visible_start + 1:-1]
            self.response = _proposal(self.tokenizer, self.tools, fields, self.spaced)
        elif token == ids['<END_OF_DOCUMENT>'] and not self.called:
            self.response = {'role': 'assistant', 'content': self.tokenizer.decode(self.tokens[self.visible_start:-1])}
        elif token not in self.tokenizer.vocabulary and not (
            (token == ids['<TOOL_CALL>'] and len(self.tokens) == self.visible_start + 1)
            or (token == ids['<DELIMETER>'] and self.called)
        ):
            self.fail('unexpected control')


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
    turn.fail('incomplete turn at token limit')
    return turn.response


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
