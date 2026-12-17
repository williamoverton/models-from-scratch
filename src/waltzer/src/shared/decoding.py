"""Next-token sampling shared by training previews and standalone releases."""

import torch


def sample_next_token(logits: torch.Tensor, temperature: float, generator: torch.Generator) -> torch.Tensor:
    """Sample the smallest prefix covering 92% of the top 50 tokens' mass."""
    scores, ids = logits.float().topk(min(50, logits.size(-1)), dim=-1)
    weights = scores.div_(temperature).softmax(dim=-1)
    # Mask by the preceding cumulative mass so the crossing token stays eligible.
    weights[..., 1:].masked_fill_(weights[..., :-1].cumsum(dim=-1) >= 0.92, 0.0)
    choice = torch.multinomial(weights, 1, generator=generator)
    return ids.gather(-1, choice)
