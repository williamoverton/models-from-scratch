"""Score the student's own public paths, never using its guesses as imitation labels."""

from dataclasses import dataclass
from math import exp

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


def _public(turn, tokenizer, markers):
    """Reject calls, broken turns, lossy UTF-8 and text that would become template controls."""
    reply = turn.response.get('content')
    if not reply or not reply.strip() or any(marker in reply for marker in markers):
        return False
    data = b''.join(tokenizer.vocabulary[token] for token in turn.tokens[turn.visible_start:-1])
    return data == reply.encode()


def play(model, tokenizer, episodes, held, markers):
    """Sample by turn depth. After an invalid turn, teach its correction instead of inventing history."""
    active = [(item, []) for item in episodes]
    finished = []
    while active:
        prompts = []
        for item, messages in active:
            request = item['turns'][len(messages) // 2]['user']
            messages.append({'role': 'user', 'content': request})
            row = reference(item, messages)
            gold = encode(tokenizer, row, held)
            if gold is None or len(gold.prompt) + LIMIT > MAX_LENGTH:
                raise ValueError(f'Blocked or overlong live history: {item["id"]}')
            prompts.append((row, gold))
        samples = rollouts.generate(model, tokenizer, [gold.prompt for _, gold in prompts],
                                    [[] for _ in active], sample=True, limit=LIMIT)
        following = []
        for (item, messages), (row, gold), turn in zip(active, prompts, samples, strict=True):
            valid = _public(turn, tokenizer, markers)
            if valid and len(messages) // 2 + 1 < len(item['turns']):
                messages.append(turn.response)
                following.append((item, messages))
            else:
                finished.append(Attempt(row, gold, turn, valid))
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
    # After the paths diverge the reference no longer defines a next token at the student's state.
    scale[events.teacher.cumsum() > index] = exp(min(0., float(logp - scores.logp[index].max())))
    return scale


@dataclass
class Feedback:
    """A completed public path with its native Waltzer tokenization and detached LFM3 events."""

    prompt: list[int]
    reply: list[int]
    events: Events
    confidence: np.ndarray

    def loss(self, model, tokenizer):
        """Differentiate through every sampled factor, never a cross-entropy on the sample."""
        sequence = torch.tensor(self.prompt + self.reply, device='cuda')
        inputs = sequence[:-1].unsqueeze(0)
        positions = torch.arange(len(self.prompt) - 1, len(inputs[0]), device='cuda')
        with autocast():
            logits = model.scores(inputs, model.hidden(inputs), (torch.zeros_like(positions), positions))
        widths = torch.as_tensor(self.events.student, device='cuda')
        ends = widths.cumsum(0)
        js = divergence(logits, sequence[len(self.prompt):], ends - widths, ends - 1,
                        torch.as_tensor(self.events.ids, device='cuda', dtype=torch.long),
                        torch.as_tensor(self.events.mass, device='cuda'), len(tokenizer.vocabulary),
                        tokenizer.control_token_ids['<END_OF_DOCUMENT>'])
        return (js * torch.as_tensor(self.confidence, device='cuda')).mean()


class Tutor:
    """Keep the frozen teacher resident; score the valid sampled replies in one causal prefill."""

    def __init__(self, teacher, tokenizer):
        self.teacher = teacher
        self.support = CommonSupport(tokenizer.vocabulary, teacher.vocab,
                                     tokenizer.control_token_ids['<END_OF_DOCUMENT>'], teacher.stop)

    def score(self, attempts):
        """Share only a verified subtotal. Never insert a reference operation the student skipped."""
        pending = []
        for attempt in attempts:
            turn = attempt.sample
            work = turn.tokens[:turn.visible_start]
            if not attempt.valid or (work and work != attempt.gold.work):
                continue
            row = dict(attempt.row)
            if not work:
                row.pop('plan', None)
            actual = self.teacher.render({**row, 'answer': turn.response['content']})
            # A short Waltzer trajectory can expand under a different byte segmentation.
            if len(actual.context) + len(actual.answer) <= MAX_LENGTH:
                pending.append((attempt, actual))
        if not pending:
            return []
        predictions = self.teacher.score([t for _, t in pending], top_k=128)
        feedback = []
        for (attempt, actual), scores in zip(pending, predictions, strict=True):
            turn = attempt.sample
            reply = turn.tokens[turn.visible_start:]
            events = self.support.project(turn.response['content'].encode(), reply[:-1], actual.answer, scores)
            if attempt.row['checked']:
                gold = self.teacher.tokenizer.encode(attempt.row['answer'], add_special_tokens=False)
                scale = _confidence(events, self.teacher, scores, actual.answer, gold)
            else:
                # Natural answers may have multiple good wordings.
                scale = np.ones_like(events.agreement)
                scale[-1] = events.agreement[-1]
            prompt = attempt.gold.prompt + turn.tokens[:turn.visible_start]
            feedback.append(Feedback(prompt, reply, events, scale))
        return feedback


class Update:
    """Accumulate six hard rows and up to three soft paths, holding just one graph at a time."""

    def __init__(self, attempts, review, tokenizer, tutor, weight):
        self.tokenizer = tokenizer
        self.weight = weight
        self.rows = [lesson(a.gold.prompt, a.gold.work + a.gold.reply) for a in attempts] + review
        self.feedback = tutor.score(attempts) if tutor is not None else []
        self.draws = len(attempts)
        self.metrics = {
            'valid': sum(a.valid for a in attempts),
            'followups': sum(len(a.row['messages']) > 1 for a in attempts),
            'checked': sum(a.row['checked'] for a in attempts),
            'correct': sum(a.row['checked'] and a.valid and a.sample.response['content'] == a.row['answer']
                           for a in attempts),
            'repeated': sum(a.valid and any(m['content'] == a.sample.response['content']
                                           for m in a.row['messages'][1::2]) for a in attempts),
            'scored': len(self.feedback),
            'teacher_events': sum(len(f.events.mass) for f in self.feedback),
            'explicit_mass': sum(float(f.events.mass.sum(1).mean()) for f in self.feedback) / self.draws,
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
            term = path.loss(model, self.tokenizer) / self.draws
            scaler.scale(self.weight * term).backward()
            soft += term.detach()
        ce, js = torch.stack([hard, soft]).tolist()
        self.metrics.update(hard_ce=ce, weighted_jsd=js)
        return ce + self.weight * js
