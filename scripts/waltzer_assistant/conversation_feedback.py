"""Score the exact no-tool continuation sampled by Waltzer under frozen LFM3."""

import re
from dataclasses import dataclass

import numpy as np
from conversation_teacher import render
from distill_alignment import CommonSupport, Predictions
from distill_lfm import LFM3, TeacherTurn
from model_tokenizer import Tokenizer


@dataclass(frozen=True)
class Feedback:
    """Event ends count targets relative to the first prediction at input index start."""

    tokens: np.ndarray
    start: int
    ends: np.ndarray
    thinking_events: int
    ids: np.ndarray
    mass: np.ndarray
    teacher_tokens: int
    metrics: dict


class Tutor:
    """Pair student and teacher paths at shared byte boundaries within each phase."""

    def __init__(self, teacher: LFM3, tokenizer: Tokenizer, instruction: str):
        self.teacher = teacher
        self.instruction = instruction
        self.vocab = tokenizer.vocabulary
        controls = tokenizer.control_token_ids
        self.think = controls['<THINK>']
        self.close = controls['<END_THINK>']
        self.eod = controls['<END_OF_DOCUMENT>']
        self.thought = CommonSupport(self.vocab, teacher.vocab, self.close, teacher.close)
        self.answer = CommonSupport(self.vocab, teacher.vocab, self.eod, teacher.stop)
        self.byte_ids = {b[0]: i for i, b in teacher.vocab.items() if len(b) == 1}
        self.literal = re.compile(r'[\udc80-\udcff]+|' + '|'.join(map(re.escape, teacher.controls)))

    def _context(self, case):
        """Keep literal teacher tags in previous model replies out of the chat template."""
        if not any(self.literal.search(m['content']) for m in case['messages']):
            return render(self.teacher, case, self.instruction)
        # Render the role boundaries normally, then insert the ordinary content.
        markers = [f'WALTZERBODY{i}END' for i in range(len(case['messages']))]
        messages = [dict(m, content=tag) for m, tag in zip(case['messages'], markers, strict=True)]
        scaffold = render(self.teacher, {'messages': messages}, self.instruction)
        text = self.teacher.tokenizer.decode(scaffold, clean_up_tokenization_spaces=False)
        assert isinstance(text, str)
        ids = []
        for message, marker in zip(case['messages'], markers, strict=True):
            left, text = text.split(marker, 1)
            ids.extend(self.teacher.tokenizer.encode(left, add_special_tokens=False))
            ids.extend(self._ordinary(message['content']))
        ids.extend(self.teacher.tokenizer.encode(text, add_special_tokens=False))
        return ids

    def _encode(self, tokens: list[int]) -> tuple[bytes, list[int]]:
        """Keep normal teacher BPE around invalid bytes and literal control spellings."""
        try:
            raw = b''.join(self.vocab[i] for i in tokens)
        except KeyError as error:
            raise ValueError(f'Unexpected sampled control or unknown ID: {error}') from error
        return raw, self._ordinary(raw.decode(errors='surrogateescape'))

    def _ordinary(self, text: str) -> list[int]:
        """Split only at byte fragments and literal control markers."""
        ids = []
        start = 0
        for match in self.literal.finditer(text):
            if start < match.start():
                ids.extend(self.teacher.tokenizer.encode(text[start:match.start()], add_special_tokens=False))
            ids.extend(self.byte_ids[b] for b in match.group().encode(errors='surrogateescape'))
            start = match.end()
        if start < len(text):
            ids.extend(self.teacher.tokenizer.encode(text[start:], add_special_tokens=False))
        return ids

    def score(self, case: dict, prompt: list[int], sample: list[int]) -> Feedback:
        """Score emitted stops only. The opening THINK is history, never a target."""
        if not sample or sample == [self.think]:
            raise ValueError('Expected at least one sampled target after the prompt or THINK')
        thinking = sample[0] == self.think
        closed = thinking and self.close in sample
        stopped = sample[-1] == self.eod
        thought = []
        answer_start = 0
        if thinking:
            split = sample.index(self.close) if closed else len(sample)
            thought = sample[1:split]
            answer_start = split + 1
        answer = sample[answer_start:len(sample) - stopped]
        thought_raw, reasoning = self._encode(thought)
        answer_raw, public = self._encode(answer)

        # Direct replies follow empty native thinking. For unfinished thinking the
        # prospective close lies strictly after the last retained prediction.
        native = self._context(case)
        turn = TeacherTurn(native, [*reasoning, self.teacher.close, *public])
        scores, = self.teacher.score([turn], top_k=128, full_turn=True)
        boundary = len(reasoning) + 1

        def project(support, raw, student, teacher, span, emitted):
            """Drop the final comparison if its stop was only prospective."""
            part = Predictions(scores.ids[span], scores.logp[span], scores.observed[span], scores.stop[span])
            events = support.project(raw, student, teacher, part)
            keep = slice(None, None if emitted else -1)
            return events.student[keep], events.ids[keep], events.mass[keep]

        sections = []
        thinking_events = 0
        if thinking:
            sections.append(project(self.thought, thought_raw, thought, reasoning, slice(boundary), closed))
            thinking_events = len(sections[0][0])
        if answer or stopped:
            sections.append(project(self.answer, answer_raw, answer, public, slice(boundary, None), stopped))
        widths, ids, mass = sections[0] if len(sections) == 1 else map(np.concatenate, zip(*sections))
        ends = np.cumsum(widths, dtype=np.int64)
        tokens = np.asarray(prompt + sample, dtype=np.int64)
        start = len(prompt) - 1 + thinking
        if ends[-1] != len(sample) - thinking or not np.array_equal(tokens[start + ends], ids[:, 0]):
            raise ValueError('Projected events must end at the actual sampled IDs')
        metrics = {}
        # Inspect the frozen teacher on the beginning and tail of the same sampled
        # thought. These windows are diagnostics, not generation or training limits.
        if reasoning:
            observed = np.exp(scores.observed[:len(reasoning)])
            close = np.exp(scores.stop[:len(reasoning) + int(closed)])
            metrics = {'teacher_close_max': float(close.max()), 'teacher_close_sum': float(close.sum()),
                       'teacher_path_start': float(observed[:128].mean()),
                       'teacher_path_tail': float(observed[-128:].mean())}
        return Feedback(tokens, start, ends, thinking_events, ids, mass,
                        len(turn.context) + len(turn.answer), metrics)
