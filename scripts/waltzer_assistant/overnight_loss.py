"""Compare ordinary assistant SFT with extra weight on context-dependent follow-ups."""

import posttrain
import torch
from open_trace_train import trace_losses
from shared.precision import autocast
from smol_chat import ChatLoss
from tool_calling.batching import Record, pack_batch
from tool_calling.settings import MICROBATCH_TOKENS


def followup(tokens, controls):
    """Locate the final user turn and the logit predicting its first reply token."""
    user, assistant = controls['<USER>'], controls['<ASSISTANT>']
    if tokens.count(user) < 2:
        return None
    last = len(tokens) - 1
    reverse = tokens[::-1]
    return last - reverse.index(user), last - reverse.index(assistant)


@torch.no_grad()
def without_history(model, inputs, targets, turn):
    """Score the identical final answer and EOD with only the final user request visible."""
    user, assistant = turn
    with autocast():
        return trace_losses(model, inputs[:, user:], targets[:, user:], assistant - user).mean()


class Objective:
    """Supervise all replies for chats, or only the specified decision for rehearsal."""

    def __init__(self, rows, tokenizer, chat, prioritize):
        self.chat = ChatLoss(rows, tokenizer) if chat else None
        self.lengths = [len(row['tokens']) - 1 for row in rows]
        self.counts = [sum(row['loss_mask']) for row in rows]
        self.turns = [None] * len(rows)
        if self.chat:
            for i, row in enumerate(rows):
                self.counts[i] += row['tokens'].count(self.chat.user) - 1
                if prioritize:
                    self.turns[i] = followup(row['tokens'], tokenizer.control_token_ids)
        self.total = sum(self.counts)
        self.metrics = {'input_tokens': sum(self.lengths), 'supervised_tokens': self.total}

    def backward(self, model, scaler, inputs, targets):
        """Reweight within a conversation, never changing its total weight in the batch."""
        if self.chat:
            self.chat.add_stops(inputs, targets)
        if not any(self.turns) and inputs.size(1) <= MICROBATCH_TOKENS:
            return posttrain._backward(model, scaler, inputs, targets)[1]

        total = torch.zeros((), device=inputs.device)
        gaps = []
        for i, length in enumerate(self.lengths):
            x, y = inputs[i:i + 1, :length], targets[i:i + 1, :length]
            turn = self.turns[i]
            isolated = without_history(model, x, y, turn) if turn else None
            with autocast():
                losses = trace_losses(model, x, y, 0)
                value = losses.sum()
                if turn and isolated is not None:
                    # No gradient through selection. Half the weight stays on all responses.
                    final = losses[turn[1]:].mean()
                    gap = isolated - final.detach()
                    gaps.append(gap)
                    value = torch.where(gap > 0, (value + self.counts[i] * final) * 0.5, value)
                loss = value / self.total
            scaler.scale(loss).backward()
            total += loss.detach()
        if gaps:
            values = torch.stack(gaps)
            self.metrics.update(history_gap=values.mean().item(), emphasized=(values > 0).sum().item())
        return total.item()


@torch.inference_mode()
def assess(model, examples, tokenizer):
    """Measure follow-up sensitivity on fixed, supplied test histories, not generated quality."""
    measurements = []
    for row in examples:
        turn = followup(row['tokens'], tokenizer.control_token_ids)
        if not turn:
            continue
        record = Record(torch.tensor(row['tokens']), torch.tensor(row['loss_mask']), 'chat')
        x, y = pack_batch([record], torch.device('cuda'))
        isolated = without_history(model, x, y, turn)
        with autocast():
            actual = trace_losses(model, x, y, turn[1]).mean()
        measurements.append(torch.stack((actual, isolated, (isolated > actual).float())))
    full, last, fraction = torch.stack(measurements).mean(0).tolist()
    return {'followups': len(measurements), 'followup_nll': full, 'isolated_nll': last,
            'context_gain': last - full, 'helped_fraction': fraction}
