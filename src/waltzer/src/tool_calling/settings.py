"""The tool fine-tuning recipe, independent of the base model architecture."""

from dataclasses import dataclass
from typing import TypedDict


class _AdamWOptions(TypedDict):
    """Optimizer arguments shared by the trainer and its saved recipe."""

    betas: tuple[float, float]
    eps: float
    weight_decay: float
    fused: bool


ADAMW_OPTIONS: _AdamWOptions = {"betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.01, "fused": True}
# Split long, padded updates on the 2080 without changing the six sampled conversations.
MICROBATCH_TOKENS = 2_304


@dataclass(frozen=True)
class ToolSettings:
    batch_size: int = 6
    seed: int = 42
    learning_rate: float = 3e-5
    warmup_steps: int = 200
    eval_interval: int = 100
    eval_batches: int = 10
    checkpoint_interval: int = 200
    sample_temperature: float = 0.9

    def learning_rate_for_update(self, update: int) -> float:
        """Return the rate for a one-based successful update number."""
        return self.learning_rate * (min(update, self.warmup_steps) / self.warmup_steps)
