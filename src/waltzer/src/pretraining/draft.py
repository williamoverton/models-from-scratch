"""One-step teacher-forced drafts for pretraining experiments."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from shared.config import ModelConfig
from shared.model import LanguageModel, TransformerBlock

from .copy_head import CopyConfig, CopyHierarchy, CopyHierarchyConfig, CopyModel
from .hierarchy import HierarchyConfig, HierarchyModel
from .pretrain_packs import IGNORE_TARGET


_STRIDE = 8


class DraftHead(nn.Module):
    """Advance a causal state using one observed token, without updating the trunk."""

    def __init__(self, dim: int):
        super().__init__()
        self.context_norm = nn.LayerNorm(dim)
        self.token_norm = nn.LayerNorm(dim)
        self.mix = nn.Linear(2 * dim, dim, bias=False)
        self.refine = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden: torch.Tensor, next_embedding: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat((self.context_norm(hidden), self.token_norm(next_embedding)), dim=-1)
        state = self.mix(inputs)
        return state + self.refine(F.silu(state))


@dataclass(frozen=True)
class DraftConfig(ModelConfig):
    """Record the auxiliary loss weight in the trial's checkpoint settings."""

    draft_weight: float = 0.2


class DraftModel(LanguageModel):
    """Keep the auxiliary module out of the normal next-token forward path."""

    def __init__(self, vocab_size: int, config: DraftConfig):
        super().__init__(vocab_size, config)
        self.draft = DraftHead(config.embedding_dim)
        self.draft_weight = config.draft_weight


def build_model(vocab_size: int, config: ModelConfig, *, pass_conditioning: bool = False) -> LanguageModel:
    """Construct the trunk before adding trial parameters so the initial weights match."""
    if isinstance(config, CopyConfig):
        model = CopyModel(vocab_size, config)
    elif isinstance(config, CopyHierarchyConfig):
        model = CopyHierarchy(vocab_size, config)
    elif isinstance(config, HierarchyConfig):
        model = HierarchyModel(vocab_size, config)
    elif isinstance(config, DraftConfig):
        model = DraftModel(vocab_size, config)
    else:
        model = LanguageModel(vocab_size, config)
    if pass_conditioning:
        for block in model.modules():
            if isinstance(block, TransformerBlock) and len(block.mixer_gates) > 1:
                width = block.attention_norm.normalized_shape[0]
                block.pass_scale = nn.Parameter(torch.zeros(2, width))
    return model


def auxiliary_loss(model: DraftModel, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Score t+2 from h[t] and target[t] (the token at t+1), sampling within each row."""
    teacher = targets[:, :-1:_STRIDE]
    missing = teacher == IGNORE_TARGET
    labels = targets[:, 1::_STRIDE].masked_fill(missing, IGNORE_TARGET)
    embedding = model.embeddings(teacher.masked_fill(missing, 0))
    draft = model.draft(hidden[:, :-1:_STRIDE], embedding)
    logits = model.logits(draft)
    total = F.cross_entropy(logits.flatten(0, 1), labels.flatten(),
                            ignore_index=IGNORE_TARGET, reduction="sum")
    # Keep graph shapes fixed and return zero when no sampled pair is supervised.
    return total / (labels != IGNORE_TARGET).sum().clamp_min(1)
