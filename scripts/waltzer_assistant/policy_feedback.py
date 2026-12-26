"""Score student paths and bounded corrections, never using guesses as imitation labels."""

from dataclasses import dataclass
from math import exp
from time import monotonic

import numpy as np
import rollouts
import torch
from cf_plan import lesson
from distill_alignment import CommonSupport, Events, divergence
from distill_data import MAX_LENGTH, StudentTurn, encode
from policy_pack import LIMIT, reference
from shared.precision import autocast
from tool_calling.turn import Turn


@dataclass
class Attempt:
    """The last reached prompt, its independently computed answer and the actual sample."""

    row: dict
    gold: StudentTurn
    sample: Turn
    valid: bool
    generated: int
    blocked_followup: bool


def _public(turn, tokenizer, markers):
    """Reject calls, broken turns, lossy UTF-8 and text that would become template controls."""
    reply = turn.response.get('content')
    if not reply or not reply.strip() or any(marker in reply for marker in markers):
        return False
    data = b''.join(tokenizer.vocabulary[token] for token in turn.tokens[turn.visible_start:-1])
    return data == reply.encode()


def play(model, tokenizer, episodes, held, markers):
    """Sample by depth and teach the last reachable request. Never patch a broken history."""
    def prompt(item, messages, generated):
        """Check the actual history: re-encoding a sampled reply can change its token count."""
        request = item['turns'][len(messages) // 2]['user']
        messages.append({'role': 'user', 'content': request})
        row = reference(item, messages)
        gold = encode(tokenizer, row, held)
        if gold is None or len(gold.prompt) + LIMIT > MAX_LENGTH:
            if not generated:
                raise ValueError(f'Blocked or overlong opening: {item["id"]}')
            return None
        return item, row, gold, generated

    active = [prompt(item, [], 0) for item in episodes]
    finished = []
    while active:
        samples = rollouts.generate(model, tokenizer, [gold.prompt for _, _, gold, _ in active],
                                    [[] for _ in active], sample=True, limit=LIMIT)
        following = []
        for (item, row, gold, generated), turn in zip(active, samples, strict=True):
            generated += len(turn.tokens)
            valid = _public(turn, tokenizer, markers)
            messages = row['messages']
            more = len(messages) // 2 + 1 < len(item['turns'])
            if valid and more:
                next_turn = prompt(item, [*messages, turn.response], generated)
                if next_turn is not None:
                    following.append(next_turn)
                    continue
            finished.append(Attempt(row, gold, turn, valid, generated, valid and more))
        active = following
    return finished


def _confidence(events, teacher, scores, observed, reference_ids):
    """Trust the verified next token at the first mismatch, not agreement with a wrong guess."""
    scale = events.agreement.copy()
    if observed == reference_ids:
        return scale
    # Both paths have precisely the same teacher prefix here, even when one ends first.
    index = next(i for i, (a, b) in enumerate(zip([*observed, teacher.stop], [*reference_ids, teacher.stop]))
                 if a != b)
    wanted = reference_ids[index] if index < len(reference_ids) else teacher.stop
    hit = np.flatnonzero(scores.ids[index] == wanted)
    if wanted == teacher.stop:
        logp = scores.stop[index]
    elif len(hit):
        logp = scores.logp[index, hit[0]]
    else:
        logp = -np.inf
    # Train the decision at the first mismatch, not a fluent continuation of a known error.
    # A shared byte span can contain several separate LFM3 decisions.
    boundary = int(np.searchsorted(events.teacher.cumsum(), index, side='right'))
    scale[boundary] = exp(min(0., float(logp - scores.logp[index].max())))
    return scale[:boundary + 1]


@dataclass
class Feedback:
    """A completed public path with its native Waltzer tokenization and detached LFM3 events."""

    prompt: list[int]
    reply: list[int]
    events: Events
    confidence: np.ndarray
    sampled: bool
    teacher_tokens: int

    def loss(self, model, tokenizer):
        """Differentiate through the comparable prefix, including the first wrong decision."""
        count = len(self.confidence)
        sizes = self.events.student[:count]
        sequence = torch.tensor(self.prompt + self.reply[:int(sizes.sum())], device='cuda')
        inputs = sequence[:-1].unsqueeze(0)
        positions = torch.arange(len(self.prompt) - 1, len(inputs[0]), device='cuda')
        with autocast():
            logits = model.scores(inputs, model.hidden(inputs), (torch.zeros_like(positions), positions))
        widths = torch.as_tensor(sizes, device='cuda')
        ends = widths.cumsum(0)
        js = divergence(logits, sequence[len(self.prompt):], ends - widths, ends - 1,
                        torch.as_tensor(self.events.ids[:count], device='cuda', dtype=torch.long),
                        torch.as_tensor(self.events.mass[:count], device='cuda'), len(tokenizer.vocabulary),
                        tokenizer.control_token_ids['<END_OF_DOCUMENT>'])
        return (js * torch.as_tensor(self.confidence, device='cuda')).mean()


class Tutor:
    """Keep the frozen teacher resident. Use one causal prefill per group of replies."""

    def __init__(self, teacher, tokenizer):
        self.teacher = teacher
        self.support = CommonSupport(tokenizer.vocabulary, teacher.vocab,
                                     tokenizer.control_token_ids['<END_OF_DOCUMENT>'], teacher.stop)

    def _path(self, attempt):
        """A broken answer gets a demonstration at the same prompt, never a fake history."""
        turn = attempt.sample
        work = turn.tokens[:turn.visible_start]
        if attempt.valid and (not work or work == attempt.gold.work):
            text = turn.response['content']
            row = {**attempt.row, 'answer': text}
            if not work:
                row.pop('plan', None)
            sample = StudentTurn(attempt.gold.prompt, work, turn.tokens[turn.visible_start:])
            actual = self.teacher.render(row)
            if len(actual.context) + len(actual.answer) <= MAX_LENGTH:
                return actual, sample, text, True
        # Never pass an invalid private calculation or raw controls into the teacher template.
        return self.teacher.render(attempt.row), attempt.gold, attempt.row['answer'], False

    def score(self, attempts):
        """Share public answer bytes; count sampled replies separately from demonstrations."""
        pending = []
        for attempt in attempts:
            teacher, student, text, sampled = self._path(attempt)
            if len(teacher.context) + len(teacher.answer) <= MAX_LENGTH:
                pending.append((teacher, student, text, sampled, attempt.row))
        if not pending:
            return []
        predictions = self.teacher.score([item[0] for item in pending], top_k=128)
        feedback = []
        for (teacher, student, text, sampled, row), scores in zip(pending, predictions, strict=True):
            events = self.support.project(text.encode(), student.reply[:-1], teacher.answer, scores)
            if row['checked']:
                gold = (teacher.answer if text == row['answer'] else
                        self.teacher.tokenizer.encode(row['answer'], add_special_tokens=False))
                scale = _confidence(events, self.teacher, scores, teacher.answer, gold)
            else:
                # Natural answers may have multiple good wordings.
                scale = np.ones_like(events.agreement)
                scale[-1] = events.agreement[-1]
            feedback.append(Feedback(student.prompt + student.work, student.reply, events, scale,
                                     sampled, len(teacher.context) + len(teacher.answer)))
        return feedback


class Update:
    """Accumulate six hard rows and up to four soft paths, holding just one graph at a time."""

    def __init__(self, attempts, review, tokenizer, tutor, weight):
        self.tokenizer = tokenizer
        self.weight = weight
        self.rows = [lesson(a.gold.prompt, a.gold.work + a.gold.reply) for a in attempts] + review
        start = monotonic()
        self.feedback = tutor.score(attempts) if tutor is not None else []
        self.draws = len(attempts)
        self.metrics = {
            'teacher_ms': (monotonic() - start) * 1000 if tutor is not None else 0.,
            'draws': self.draws,
            'turns': sum((len(a.row['messages']) + 1) // 2 for a in attempts),
            'generated_tokens': sum(a.generated for a in attempts),
            'blocked_followups': sum(a.blocked_followup for a in attempts),
            'valid': sum(a.valid for a in attempts),
            'followups': sum(len(a.row['messages']) > 1 for a in attempts),
            'checked': sum(a.row['checked'] for a in attempts),
            'correct': sum(a.row['checked'] and a.valid and a.sample.response['content'] == a.row['answer']
                           for a in attempts),
            'repeated': sum(a.valid and any(m['content'] == a.sample.response['content']
                                           for m in a.row['messages'][1::2]) for a in attempts),
            'scored': len(self.feedback),
            'sampled_paths': sum(f.sampled for f in self.feedback),
            'demonstrations': sum(not f.sampled for f in self.feedback),
            'teacher_inputs': sum(f.teacher_tokens for f in self.feedback),
            'teacher_events': sum(len(f.confidence) for f in self.feedback),
            'cut_at_error': sum(len(f.confidence) < len(f.events.mass) for f in self.feedback),
            'explicit_mass': sum(float(f.events.mass[:len(f.confidence)].sum(1).mean())
                                 for f in self.feedback) / self.draws,
            'teacher_trust': sum(float(f.confidence.mean()) for f in self.feedback) / self.draws,
        }

    def backward(self, model, scaler, inputs, targets):
        """Balance replies, not tokens: a one-word decision counts as much as a paragraph."""
        hard = torch.zeros((), device=inputs.device)
        soft = torch.zeros_like(hard)
        for i, row in enumerate(self.rows):
            length = len(row['tokens']) - 1
            with autocast():
                nll = model.loss(inputs[i:i + 1, :length], targets[i:i + 1, :length],
                                 reduction='mean', sparse_targets=True) / len(self.rows)
            scaler.scale(nll).backward()
            hard += nll.detach()
        for path in self.feedback:
            if not path.confidence.any():
                continue
            term = path.loss(model, self.tokenizer) / self.draws
            scaler.scale(self.weight * term).backward()
            soft += term.detach()
        ce, js = torch.stack([hard, soft]).tolist()
        self.metrics.update(hard_ce=ce, weighted_jsd=js)
        return ce + self.weight * js
