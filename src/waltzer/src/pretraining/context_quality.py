"""Measure whether the real document prefix helps predict an unseen continuation."""

from statistics import fmean

import numpy as np
import torch
from torch.nn import functional as F

from .draft import DraftModel
from .pretrain_mix import SOURCES


def _excerpts(split, source_index: int, eod: int, final: bool, *, distant: bool = False) -> np.ndarray:
    """Reserve disjoint rows for development and confirmation, outside routine validation."""
    if split.windows_per_row != 1 or split.context_length != 800:
        raise ValueError("These probes require one 800-token window per packed row.")
    # Mirror the fixed 60 validation windows; reserve the replication seed too.
    reserved = set()
    for seed in (42, 73):
        rng = np.random.default_rng([seed, source_index, 0, 1])
        reserved.update(rng.choice(len(split), 60, replace=False))
    rng = np.random.default_rng([6104, source_index])
    # The distance study skips both ordinary 64-row splits before taking longer spans.
    skip, length, count = (128, 640, 24) if distant else (0, 256, 64)
    excerpts = []
    for row in rng.permutation(len(split)):
        if row in reserved:
            continue
        shard = int(split.ends.searchsorted(row, side='right'))
        start = split.ends[shard - 1] if shard else 0
        ids = split.shards[shard][row - start, :800]
        # Find a continuous span without crossing a document break.
        cuts = np.r_[-1, np.flatnonzero(ids == eod), len(ids)]
        gaps = np.diff(cuts) - 1
        index = int(gaps.argmax())
        if skip and gaps[index] >= 256:
            skip -= 1
            continue
        if gaps[index] < length:
            continue
        first = cuts[index] + 1 + rng.integers(gaps[index] - length + 1)
        excerpts.append(ids[first:first + length])
        if len(excerpts) == 2 * count:
            return np.stack(excerpts[count:] if final else excerpts[:count])
    raise ValueError(f'Insufficient held-out passages for {SOURCES[source_index]}')


@torch.inference_mode()
def context_quality(model, validation, eod: int, *, final: bool = False) -> dict:
    """Score identical suffixes after real and unrelated same-source prefixes.

    Preserve the 32 tokens immediately before each scored span in both conditions,
    so a broken sentence at the splice does not count directly toward the effect.
    """
    device = model.embeddings.token_embedding.weight.device
    scores = {}
    agreement = []
    for index, source in enumerate(SOURCES):
        passages = _excerpts(validation[source], index, eod, final)
        ids = torch.as_tensor(passages, device=device, dtype=torch.long)
        swapped = torch.cat((ids[:, :160].roll(1, 0), ids[:, 160:]), dim=1)
        rows = []
        for batch in torch.cat((ids, swapped)).split(4):
            hidden = model.hidden(batch[:, :-1])
            logits = model.scores(batch[:, :-1], hidden, (slice(None), slice(191, None))).float()
            if isinstance(model, DraftModel) and len(rows) * len(batch) < len(ids):
                # Same teacher prefixes, NOT measured acceptance on generated text.
                teacher = model.embeddings(batch[:, 191:-1])
                draft = model.draft(hidden[:, 190:-1], teacher)
                agreement.append((model.logits(draft).argmax(-1) == logits.argmax(-1)).float().mean())
            losses = F.cross_entropy(logits.flatten(0, 1), batch[:, 192:].flatten(), reduction='none')
            rows.append(losses.view(len(batch), 64).mean(dim=1))
        real, foil = torch.cat(rows).view(2, -1).tolist()
        scores[source] = {'real': real, 'shuffled': foil}
    true = [x for values in scores.values() for x in values['real']]
    delta = [y - x for values in scores.values() for x, y in zip(values['real'], values['shuffled'], strict=True)]
    result = {'suffix_nll': fmean(true), 'prefix_gain': fmean(delta),
              'prefix_win_rate': fmean(d > 0 for d in delta), 'passages': scores}
    if agreement:
        result['teacher_top1_agreement'] = torch.stack(agreement).mean().item()
    return result
