"""Learn from LFM3 on Waltzer's own replies, without reference answers or a judge."""

from dataclasses import dataclass
from itertools import takewhile
from time import monotonic

import numpy as np
import rollouts
import torch
from cf_plan import _key, lesson, prefix
from distill_alignment import CommonSupport, divergence
from distill_data import MAX_LENGTH
from distill_lfm import TeacherTurn
from lesson_plan import BATCH
from policy_pack import LIMIT
from shared.precision import autocast


@dataclass
class Attempt:
    """The last reached prompt and public path, with native teacher IDs if LFM3 wrote it."""

    messages: list[dict]
    prompt: list[int]
    reply: list[int]
    text: str
    generated: int
    complete: bool
    blocked: bool
    draft: TeacherTurn | None = None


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


def play(model, tokenizer, episodes, held, markers, *, tutor):
    """Only completed student replies can enter history, even in the teacher-prefix experiment."""
    active = []
    for users in episodes:
        messages = [{'role': 'user', 'content': users[0]}]
        prompt = _prompt(tokenizer, messages, held)
        if prompt is None:
            raise ValueError('Blocked or overlong opening in the prepared plan')
        active.append((users, messages, prompt, 0))
    finished, terminal = [], []
    while active:
        if tutor.prefix_tokens:
            # Batch all final questions together, even across different conversation lengths.
            ongoing = []
            for entry in active:
                users, messages, prompt, generated = entry
                if len(messages) == 2 * len(users) - 1:
                    terminal.append((messages, prompt, generated))
                else:
                    ongoing.append(entry)
            active = ongoing
            if not active:
                break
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
    if terminal:
        finished.extend(tutor.draft(terminal, tokenizer, markers))
    return finished


class Tutor:
    """Keep LFM3 resident and align its probabilities to the student's public byte paths."""

    def __init__(self, teacher, tokenizer, opening_weight=0., guidance='', prefix_tokens=0, *, forward_kl=False):
        self.teacher = teacher
        self.forward_kl = forward_kl
        self.prefix_tokens = prefix_tokens
        self.system = [{'role': 'system', 'content': guidance}] if guidance else []
        self.stop = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
        self.support = CommonSupport(tokenizer.vocabulary, teacher.vocab, self.stop, teacher.stop)
        self.opening_weight = opening_weight
        self.destinations = self.support.opening_map() if opening_weight else None

    def _render(self, i, messages, text):
        """Only the teacher receives the optional system instruction."""
        history = self.system + messages if self.system else messages
        return self.teacher.render({'id': i, 'messages': history, 'answer': text})

    def draft(self, terminal, tokenizer, markers):
        """Keep a bounded, reversible prefix of the teacher path, never a hard answer label."""
        starts = [self._render(i, messages, '') for i, (messages, _, _) in enumerate(terminal)]
        paths = self.teacher.draft(starts, self.prefix_tokens)
        for (history, prompt, generated), start, path in zip(terminal, starts, paths, strict=True):
            stopped = path[-1] == self.teacher.stop
            pieces = path[:-1] if stopped else path
            # A cap can bisect a UTF-8 character. Shorten only at native teacher boundaries.
            while pieces:
                raw = b''.join(self.teacher.vocab[i] for i in pieces)
                try:
                    text = raw.decode()
                except UnicodeDecodeError:
                    text = None
                if text is not None and not any(m in text for m in markers):
                    reply = tokenizer.encode(text)
                    if len(reply) <= LIMIT:
                        break
                pieces.pop()
                stopped = False
            else:
                reply, text = [], ''
            yield Attempt(history, prompt, reply, text, generated, stopped and bool(text.strip()), False,
                          TeacherTurn(start.context, pieces))

    def score(self, attempts):
        """One teacher prefill per group. Even an empty reply has a first-token distribution."""
        turns = [a.draft or self._render(i, a.messages, a.text) for i, a in enumerate(attempts)]
        predictions = self.teacher.score(turns, top_k=128, include_opening=self.destinations is not None)
        events = [self.support.project(a.text.encode(), a.reply, t.answer, p)
                  for a, t, p in zip(attempts, turns, predictions, strict=True)]
        openings = None
        if self.destinations is not None:
            # Merge all next-piece probabilities mapping to the same prefix, not just the shortlist.
            projected = np.stack([np.bincount(self.destinations, weights=p.opening) for p in predictions])
            openings = torch.as_tensor(projected, dtype=torch.float32, device='cuda')
        return events, openings, sum(len(t.context) + len(t.answer) for t in turns)


def _soft_loss(model, inputs, targets, events, tokenizer, opening, forward_kl):
    """Return the path divergence and, when requested, separate first-choice soft cross-entropy."""
    widths = torch.as_tensor(events.student, device=inputs.device)
    ends = widths.cumsum(0)
    start = inputs.size(1) - int(events.student.sum())
    positions = torch.arange(start, inputs.size(1), device=inputs.device)
    with autocast():
        scores = model.scores(inputs, model.hidden(inputs), (torch.zeros_like(positions), positions))
    ordinary = len(tokenizer.vocabulary)
    stop = tokenizer.control_token_ids['<END_OF_DOCUMENT>']
    distance = divergence(scores, targets[0, start:], ends - widths, ends - 1,
                          torch.as_tensor(events.ids, device=inputs.device, dtype=torch.long),
                          torch.as_tensor(events.mass, device=inputs.device), ordinary, stop,
                          forward_kl=forward_kl).mean()
    if opening is None:
        return distance, None
    # The first public choice shares an exact byte boundary even when the sampled path diverges.
    public = torch.cat((scores[0, :ordinary], scores[0, stop, None]))
    return distance, -(opening * public.log_softmax(0)).sum()


class Update:
    """Use soft targets for live draws and hard targets only for the two replay rows."""

    def __init__(self, attempts, review, tokenizer, tutor, weight):
        self.tokenizer = tokenizer
        self.weight = weight
        self.forward_kl = tutor is not None and tutor.forward_kl
        if tutor is None:
            self.rows = review
            self.events, self.openings, self.opening_weight = [], None, 0.
            self.metrics = {}
            return
        start = monotonic()
        self.opening_weight = tutor.opening_weight
        self.events, self.openings, teacher_tokens = tutor.score(attempts)
        # Live IDs index paths, not imitation labels. EOD indexes the stop alternative
        # at the last prefix, even when sampling hit the cap instead of stopping.
        self.rows = [lesson(a.prompt, [*a.reply, tutor.stop]) for a in attempts] + review
        self.metrics = {
            'teacher_ms': (monotonic() - start) * 1000,
            'draws': len(attempts),
            'turns': sum((len(a.messages) + 1) // 2 for a in attempts),
            'generated_tokens': sum(a.generated for a in attempts),
            'teacher_paths': sum(a.draft is not None for a in attempts),
            'teacher_prefix_tokens': sum(len(a.draft.answer) for a in attempts if a.draft is not None),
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
        first = torch.zeros_like(hard)
        for i, row in enumerate(self.rows):
            length = len(row['tokens']) - 1
            x, y = inputs[i:i + 1, :length], targets[i:i + 1, :length]
            if i < len(self.events):
                target = self.openings[i] if self.openings is not None else None
                distance, opening = _soft_loss(model, x, y, self.events[i], self.tokenizer, target, self.forward_kl)
                soft += distance.detach()
                loss = self.weight * distance
                if opening is not None:
                    first += opening.detach()
                    loss = loss + self.opening_weight * opening
            else:
                with autocast():
                    loss = model.loss(x, y, reduction='mean', sparse_targets=True)
                hard += loss.detach()
            # Keep each review at 1/6 even when the four teacher gradients are absent.
            scaler.scale(loss / BATCH).backward()
        ce, distance, opening_ce = torch.stack([hard, soft, first]).tolist()
        self.metrics['replay_ce'] = ce / (len(self.rows) - len(self.events))
        if self.events:
            self.metrics['live_forward_kl' if self.forward_kl else 'live_jsd'] = distance / len(self.events)
        if self.openings is not None:
            self.metrics['opening_ce'] = opening_ce / len(self.events)
        return (ce + self.weight * distance + self.opening_weight * opening_ce) / BATCH
