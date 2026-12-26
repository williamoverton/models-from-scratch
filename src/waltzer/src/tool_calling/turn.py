"""Parse one assistant turn without dispatching tools."""

import torch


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

    def fail(self, message: str) -> dict:
        """Do not return an unfinished operation as answer text, even on errors."""
        self.response = {'error': message}
        if '<THINK>' not in self.controls:
            self.response['raw'] = self.tokenizer.decode(self.tokens)
        return self.response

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
