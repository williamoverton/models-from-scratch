"""Preserve the parent's first decision on tool menus from its training plan."""

import json
from pathlib import Path

import torch
from posttrain import _state
from shared.precision import autocast
from tool_calling.prepare_data import _sha256
from tool_calling.tool_base import load_assistant
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

_PROMPTS = 4


class MenuReference:
    """Match a frozen assistant on menu prefixes, without replaying its answers."""

    def __init__(self, parent: Path, weight: float):
        """Read only the updates completed by this checkpoint."""
        lab = parent.parents[1]
        plan = lab / f'{parent.parent.name}.jsonl'
        state = _state(parent)
        digest = state['identity'].get('plan')
        if not digest or _sha256(plan) != digest:
            raise ValueError('Menu preservation needs the original plan used for the parent checkpoint')
        self.weight = weight
        self.identity = {'plan': digest, 'prompts_per_update': _PROMPTS, 'weight': weight, 'version': 1}
        self.parent, tokenizer = load_assistant(lab, parent)
        self.parent.eval().requires_grad_(False)
        control = tokenizer.control_token_ids
        self.prefixes = []
        with plan.open('rb') as stream:
            for _ in range(state['step']):
                _, batch = json.loads(stream.readline())
                for row in batch:
                    tokens = row['tokens']
                    if tokens[0] == control['<TOOL>']:
                        end = tokens.index(control['<ASSISTANT>']) + 1
                        self.prefixes.append(torch.tensor(tokens[:end]))
        if not self.prefixes:
            raise ValueError('No menu prefixes in the parent training updates')
        self.rows = torch.arange(_PROMPTS, device='cuda')
        self.legal = torch.tensor([*range(len(tokenizer.vocabulary)), control['<THINK>'],
                                   control['<TOOL_CALL>']], device='cuda')

    def loss(self, model, step: int) -> torch.Tensor:
        """Return mean opening KL(parent || student) for a zero-based update."""
        start = step * _PROMPTS
        batch = [self.prefixes[(start + i) % len(self.prefixes)] for i in range(_PROMPTS)]
        ids = pad_sequence(batch, batch_first=True).cuda()
        ends = torch.tensor([len(tokens) - 1 for tokens in batch], device='cuda')

        def openings(assistant):
            """Normalize only legal first tokens at each unpadded prompt end."""
            with autocast():
                scores = assistant.scores(ids, assistant.hidden(ids), (self.rows, ends))
            return scores.index_select(1, self.legal).float().log_softmax(1)

        with torch.no_grad():
            reference = openings(self.parent)
        return F.kl_div(openings(model), reference, reduction='batchmean', log_target=True)
