"""Learn from LFM3 on Waltzer's own replies, without reference answers or a judge."""

from dataclasses import dataclass
from itertools import takewhile
from time import monotonic

import rollouts
import torch
from cf_plan import _key, lesson, prefix
from distill_alignment import CommonSupport, divergence
from distill_data import MAX_LENGTH
from policy_pack import LIMIT
from shared.precision import autocast


@dataclass
class Attempt:
    """The last reached prompt, the student's own public prefix and rollout statistics."""

    messages: list[dict]
    prompt: list[int]
    reply: list[int]
    text: str
    generated: int
    complete: bool
    blocked: bool


def _public(turn, tokenizer, markers):
    """Keep the original byte pieces before stop, truncation or a malformed control."""
    vocab = tokenizer.vocabulary
    tokens = list(takewhile(vocab.__contains__, turn.tokens[turn.visible_start:]))
    try:
        text = b''.join(vocab[t] for t in tokens).decode()
    except UnicodeDecodeError:
        return [], ''
    if any(marker in text for marker in markers):
        return [], ''
    return tokens, text


def _prompt(tokenizer, messages, held):
    """Don't hide a reserved conversation behind an extra exchange."""
    tokens = prefix(tokenizer, {'tools': [], 'messages': messages})
    if len(tokens) + LIMIT > MAX_LENGTH:
        return None
    user = tokenizer.control_token_ids['<USER>']
    if any(_key(tokens[i:]) in held for i, t in enumerate(tokens) if t == user):
        return None
    return tokens


def play(model, tokenizer, episodes, held, markers):
    """Sample by turn. Only a completed public reply can enter the next turn's history."""
    active = []
    for users in episodes:
        messages = [{'role': 'user', 'content': users[0]}]
        prompt = _prompt(tokenizer, messages, held)
        if prompt is None:
            raise ValueError('Blocked or overlong opening in the prepared plan')
        active.append((users, messages, prompt, 0))
    finished = []
    while active:
        samples = rollouts.generate(model, tokenizer, [a[2] for a in active], [[] for _ in active],
                                    sample=True, limit=LIMIT)
        following = []
        for (users, messages, prompt, generated), turn in zip(active, samples, strict=True):
            generated += len(turn.tokens)
            reply, text = _public(turn, tokenizer, markers)
            complete = bool(text.strip()) and turn.response.get('content') == text
            depth = (len(messages) + 1) // 2
            if complete and depth < len(users):
                history = [*messages, turn.response, {'role': 'user', 'content': users[depth]}]
                next_prompt = _prompt(tokenizer, history, held)
                if next_prompt is not None:
                    following.append((users, history, next_prompt, generated))
                    continue
            # A private operation conditions Waltzer only. Never copy it into LFM3's chat.
            finished.append(Attempt(messages, prompt + turn.tokens[:turn.visible_start], reply, text,
                                    generated, complete, depth < len(users)))
        active = following
    return finished


class Tutor:
    """Keep LFM3 resident and align its probabilities to the student's public byte paths."""

    def __init__(self, teacher, tokenizer):
        self.teacher = teacher
        self.stop = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
        self.support = CommonSupport(tokenizer.vocabulary, teacher.vocab, self.stop, teacher.stop)

    def score(self, attempts):
        """One teacher prefill per group. Even an empty reply has a first-token distribution."""
        turns = [self.teacher.render({'id': i, 'messages': a.messages, 'answer': a.text})
                 for i, a in enumerate(attempts)]
        predictions = self.teacher.score(turns, top_k=128)
        events = [self.support.project(a.text.encode(), a.reply, t.answer, p)
                  for a, t, p in zip(attempts, turns, predictions, strict=True)]
        return events, sum(len(t.context) + len(t.answer) for t in turns)


def _soft_loss(model, inputs, targets, events, tokenizer):
    """Compare all aligned next-token choices, including the final stop-versus-continue choice."""
    widths = torch.as_tensor(events.student, device=inputs.device)
    ends = widths.cumsum(0)
    start = inputs.size(1) - int(events.student.sum())
    positions = torch.arange(start, inputs.size(1), device=inputs.device)
    with autocast():
        scores = model.scores(inputs, model.hidden(inputs), (torch.zeros_like(positions), positions))
    return divergence(scores, targets[0, start:], ends - widths, ends - 1,
                      torch.as_tensor(events.ids, device=inputs.device, dtype=torch.long),
                      torch.as_tensor(events.mass, device=inputs.device), len(tokenizer.vocabulary),
                      tokenizer.control_token_ids['<END_OF_DOCUMENT>']).mean()


class Update:
    """Use soft targets for live draws and hard targets only for the two replay rows."""

    def __init__(self, attempts, review, tokenizer, tutor, weight):
        self.tokenizer = tokenizer
        self.weight = weight
        start = monotonic()
        self.events, teacher_tokens = tutor.score(attempts)
        # Live IDs index paths, not imitation labels. EOD indexes the stop alternative
        # at the last prefix, even when sampling hit the cap instead of stopping.
        self.rows = [lesson(a.prompt, [*a.reply, tutor.stop]) for a in attempts] + review
        self.metrics = {
            'teacher_ms': (monotonic() - start) * 1000,
            'draws': len(attempts),
            'turns': sum((len(a.messages) + 1) // 2 for a in attempts),
            'generated_tokens': sum(a.generated for a in attempts),
            'blocked_followups': sum(a.blocked for a in attempts),
            'valid': sum(a.complete for a in attempts),
            'followups': sum(len(a.messages) > 1 for a in attempts),
            'repeated': sum(a.complete and any(m['content'] == a.text for m in a.messages[1::2]) for a in attempts),
            'teacher_inputs': teacher_tokens,
            'teacher_events': sum(len(e.mass) for e in self.events),
            'explicit_mass': sum(float(e.mass.sum(1).mean()) for e in self.events) / len(attempts),
        }

    def backward(self, model, scaler, inputs, targets):
        """Accumulate one graph at a time. Overflow retries reuse the same paths and scores."""
        hard = torch.zeros((), device=inputs.device)
        soft = torch.zeros_like(hard)
        for i, row in enumerate(self.rows):
            length = len(row['tokens']) - 1
            x, y = inputs[i:i + 1, :length], targets[i:i + 1, :length]
            if i < len(self.events):
                loss = _soft_loss(model, x, y, self.events[i], self.tokenizer)
                soft += loss.detach()
                loss = self.weight * loss
            else:
                with autocast():
                    loss = model.loss(x, y, reduction='mean', sparse_targets=True)
                hard += loss.detach()
            scaler.scale(loss / len(self.rows)).backward()
        ce, js = torch.stack([hard, soft]).tolist()
        self.metrics.update(replay_ce=ce / (len(self.rows) - len(self.events)), live_jsd=js / len(self.events))
        return (ce + self.weight * js) / len(self.rows)
