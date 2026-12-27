"""Common-support distillation for two byte BPEs (https://arxiv.org/abs/2610.28895).

Each text span has one semantic stop. Use separate spans for thinking and answers
when teaching a full turn. Each model keeps its own history and control vocabulary.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Predictions:
    """Teacher shortlist, plus log probabilities of the reference and stop at every step."""

    ids: np.ndarray
    logp: np.ndarray
    observed: np.ndarray
    stop: np.ndarray
    opening: np.ndarray | None = None


@dataclass(frozen=True)
class Events:
    """One row per shared chunk. Lengths count tokens, including the final 1:1 stop."""

    student: np.ndarray
    teacher: np.ndarray
    ids: np.ndarray
    mass: np.ndarray
    agreement: np.ndarray


def _boundaries(pieces: list[bytes]) -> np.ndarray:
    """Measure offsets in raw bytes, including fragments of a single UTF-8 character."""
    return np.cumsum([0, *map(len, pieces)])


class CommonSupport:
    """Index identical single-token events once. Match split events in their actual context."""

    def __init__(self, student: Mapping[int, bytes], teacher: dict[int, bytes],
                 student_stop: int, teacher_stop: int):
        self.student, self.teacher = student, teacher
        self.student_stop, self.teacher_stop = student_stop, teacher_stop
        self.lookup = {piece: token for token, piece in student.items()}
        if (len(self.lookup) != len(student) or len(set(teacher.values())) != len(teacher)
                or b'' in self.lookup or b'' in teacher.values()):
            raise ValueError('Expected distinct, nonempty byte pieces in each vocabulary')
        self.common = np.full(max(max(teacher), teacher_stop) + 1, -1, dtype=np.int32)
        for token, piece in teacher.items():
            self.common[token] = self.lookup.get(piece, -1)

    def opening_map(self) -> np.ndarray:
        """Map each teacher piece to its longest available student prefix at the same byte boundary."""
        destinations = np.empty(len(self.teacher) + 1, dtype=np.intp)
        for token, piece in self.teacher.items():
            # The byte vocabulary has single-byte fallbacks even inside a UTF-8 character.
            for end in range(len(piece), 0, -1):
                match = self.lookup.get(piece[:end])
                if match is not None:
                    destinations[token] = match
                    break
            else:
                raise ValueError(f'No student prefix for teacher piece {piece!r}')
        # Both compact probability vectors put semantic stop immediately after ordinary text.
        destinations[-1] = len(self.student)
        return destinations

    def project(self, text: bytes, student: list[int], teacher: list[int], scores: Predictions) -> Events:
        """Pair equal byte spans; keep probabilities of token paths, not a renormalized top-k."""
        s = [self.student[token] for token in student]
        t = [self.teacher[token] for token in teacher]
        # An empty rollout still compares next-token probabilities at the opening.
        if b''.join(s) != text or b''.join(t) != text:
            raise ValueError('Assistant bytes changed in tokenization')
        if len(scores.observed) != len(t) + 1:
            raise ValueError('Expected predictions for the answer and its stop')

        # Consecutive shared boundaries define the smallest comparable chunks.
        _, sb, tb = np.intersect1d(_boundaries(s), _boundaries(t), assume_unique=True, return_indices=True)
        sw, tw = np.append(np.diff(sb), 1), np.append(np.diff(tb), 1)
        last = tb + tw - 1
        top = scores.ids[last]
        ids = np.full((len(last), top.shape[1] + 2), -1, dtype=np.int32)
        ids[:, 0] = np.asarray([*student, self.student_stop])[sb + sw - 1]
        one = (sw == 1) & (tw == 1)
        ids[one, 1] = self.student_stop
        ids[-1, 1] = -1  # Stop is already the observed event on this row.
        ids[one, 2:] = self.common[top[one]]

        # Fix both observed prefixes and vary the last token. On many:many
        # spans the realized path vs its complement is the whole support.
        for i in np.flatnonzero((sw == 1) != (tw == 1)):
            prefix = b''.join(s[sb[i]:sb[i] + sw[i] - 1])
            other = b''.join(t[tb[i]:last[i]])
            for k, token in enumerate(top[i], 2):
                if token == self.teacher_stop:
                    continue
                candidate = other + self.teacher[token]
                if candidate.startswith(prefix):
                    ids[i, k] = self.lookup.get(candidate[len(prefix):], -1)
        # The observed event and stop have dedicated columns even outside top-k.
        ids[:, 2:][ids[:, 2:] == ids[:, :1]] = -1
        logp = np.column_stack((scores.observed[last], scores.stop[last], scores.logp[last]))
        cumulative = np.cumsum(np.insert(scores.observed, 0, 0.), dtype=np.float64)
        prefix_lp = cumulative[last] - cumulative[tb]
        mass = np.exp(logp + prefix_lp[:, None]).astype(np.float32)
        mass[ids < 0] = 0
        if not np.isfinite(mass).all() or np.any(mass.sum(1) > 1.00001):
            raise FloatingPointError('Teacher event probabilities are not disjoint and finite')
        # Compare with the teacher's best next token at each *same forced prefix*,
        # even if that token has no matching Waltzer piece. This is not a beam score.
        gaps = np.minimum(scores.observed - scores.logp.max(1), 0.)
        agreement = np.exp(np.add.reduceat(gaps, tb))
        return Events(sw, tw, ids, mass, agreement)


def _with_remainder(probabilities: torch.Tensor) -> torch.Tensor:
    """Keep all excluded alternatives in one event, including unmatched vocabulary."""
    tail = (1 - probabilities.sum(1, keepdim=True)).clamp_min(0)
    return torch.cat((probabilities, tail), dim=1)


def _log_other(scores, norm, labels, first, last, ids, cumulative, ordinary, eod):
    """Sum paths by where they first leave a chunk, avoiding 1 minus a near-certain probability."""
    # Until the last token only the observed prefix continues. At the end,
    # every explicitly aligned alternative belongs outside the remainder.
    other = torch.cat((scores[:, :ordinary], scores[:, eod, None]), dim=1)
    other.scatter_(1, labels.clamp_max(ordinary)[:, None], -torch.inf)
    explicit = torch.where(ids < 0, labels[last, None], ids)
    other[last[:, None], explicit.clamp_max(ordinary)] = -torch.inf
    leave = other.logsumexp(1) - norm

    # These are disjoint events: reach each position, then take an unlisted token.
    chunks = torch.arange(len(first), device=first.device)
    group = torch.repeat_interleave(chunks, last - first + 1, output_size=len(labels))
    reach = (cumulative[:-1] - cumulative[first[group]]).float()
    tail = norm.new_zeros(len(first)).scatter_add_(0, group, (reach + leave).exp())
    return tail.clamp_min(1e-30).log()


def divergence(scores, labels, first, last, ids, mass, ordinary, eod, *, forward_kl=False):
    """Per-chunk Jensen-Shannon or KL(teacher || student) through all student factors.

    Scores are [active targets, vocab], after mixing the vocabulary and copy heads.
    `first` and `last` are inclusive indices into the row-major active targets.
    Opening THINK is a hard target, not a byte event shared by the two tokenizers.
    """
    # Condition both sides on text or stop. Never compare unrelated control languages.
    norm = torch.logaddexp(scores[:, :ordinary].logsumexp(1), scores[:, eod])
    realized = scores.gather(1, labels[:, None]).squeeze(1) - norm
    # The small prefix scan uses double precision so subtracting adjacent sums
    # late in the batch doesn't lose the probability of a near-certain prefix.
    cumulative = torch.nn.functional.pad(realized.cumsum(0, dtype=torch.float64), (1, 0))
    prefix_lp = (cumulative[last] - cumulative[first]).float()
    final_lp = scores[last[:, None], ids.clamp_min(0)] - norm[last, None]
    path = prefix_lp[:, None] + final_lp
    q = _with_remainder(mass)
    if forward_kl:
        # Keep rare split paths in log space. Padded alternatives have zero teacher mass.
        other = _log_other(scores, norm, labels, first, last, ids, cumulative, ordinary, eod)
        logp = torch.cat((path, other[:, None]), dim=1)
        return (q * (q.clamp_min(1e-30).log() - logp)).sum(1)
    p = _with_remainder(path.exp().masked_fill(ids < 0, 0.))
    # Empty padding cells and a perfectly certain stop must have finite derivatives.
    log_mean = ((p + q) * 0.5).clamp_min(1e-30).log()
    left = p * (p.clamp_min(1e-30).log() - log_mean)
    right = q * (q.clamp_min(1e-30).log() - log_mean)
    return 0.5 * (left + right).sum(1)
