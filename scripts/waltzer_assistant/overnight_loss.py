"""Compare token weighting, follow-up emphasis and equal reply weights in chat SFT."""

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
    """Return one loss per final reply token and EOD, with only the last user request visible."""
    user, assistant = turn
    with autocast():
        return trace_losses(model, inputs[:, user:], targets[:, user:], assistant - user)


def _context_loss(baseline, final, isolated):
    """Move a quarter of the conversation's weight to history-sensitive final tokens."""
    # A name may be much easier or harder to predict with history. Don't learn to inflate the gap.
    difference = (isolated - final.detach()).abs()
    weights = difference / difference.sum().clamp_min(1e-8)
    # Identical predictions leave the original equal-reply objective untouched.
    return baseline + 0.25 * ((final - baseline) * weights).sum()


def _reply_spans(tokens, controls):
    """Slice shifted labels from each assistant's first prediction through its stop."""
    assistant, user = controls['<ASSISTANT>'], controls['<USER>']
    start = None
    for i, token in enumerate(tokens):
        if token == assistant:
            start = i
        elif token == user and start is not None:
            # At i-1 the target was replaced by EOD, but the next input stays USER.
            yield start, i
            start = None
    yield start, len(tokens) - 1


class Objective:
    """Supervise all replies for chats, or only the specified decision for rehearsal."""

    def __init__(self, rows, tokenizer, chat, variant):
        self.chat = ChatLoss(rows, tokenizer) if chat else None
        self.lengths = [len(row['tokens']) - 1 for row in rows]
        self.counts = [sum(row['loss_mask']) for row in rows]
        self.turns = [None] * len(rows)
        self.replies = []
        if self.chat:
            for i, row in enumerate(rows):
                self.counts[i] += row['tokens'].count(self.chat.user) - 1
                if variant in ('history', 'context'):
                    self.turns[i] = followup(row['tokens'], tokenizer.control_token_ids)
                if variant in ('turns', 'context'):
                    self.replies.append(list(_reply_spans(row['tokens'], tokenizer.control_token_ids)))
        self.total = sum(self.counts)
        self.metrics = {'input_tokens': sum(self.lengths), 'supervised_tokens': self.total}

    def backward(self, model, scaler, inputs, targets):
        """Only chat batches change reduction. Rehearsal keeps its ordinary token loss."""
        if self.chat:
            self.chat.add_stops(inputs, targets)
        if not self.replies and not any(self.turns) and inputs.size(1) <= MICROBATCH_TOKENS:
            return posttrain._backward(model, scaler, inputs, targets)[1]

        total = torch.zeros((), device=inputs.device)
        gaps = []
        for i, length in enumerate(self.lengths):
            x, y = inputs[i:i + 1, :length], targets[i:i + 1, :length]
            turn = self.turns[i]
            isolated = without_history(model, x, y, turn) if turn else None
            with autocast():
                losses = trace_losses(model, x, y, 0)
                if self.replies:
                    # Each conversation has one vote; divide it evenly among its replies.
                    means = torch.stack([losses[a:b].mean() for a, b in self.replies[i]])
                    value = means.mean()
                    if turn and isolated is not None:
                        value = _context_loss(value, losses[turn[1]:], isolated)
                    loss = value / len(self.lengths)
                else:
                    value = losses.sum()
                    if turn and isolated is not None:
                        # No gradient through selection. Half the weight stays on all responses.
                        final = losses[turn[1]:].mean()
                        gap = isolated.mean() - final.detach()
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
        isolated = without_history(model, x, y, turn).mean()
        with autocast():
            actual = trace_losses(model, x, y, turn[1]).mean()
        measurements.append(torch.stack((actual, isolated, (isolated > actual).float())))
    full, last, fraction = torch.stack(measurements).mean(0).tolist()
    return {'followups': len(measurements), 'followup_nll': full, 'isolated_nll': last,
            'context_gain': last - full, 'helped_fraction': fraction}
