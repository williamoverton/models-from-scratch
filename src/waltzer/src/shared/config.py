"""Waltzer v1.1 architecture shared by training, evaluation and inference."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Self


type BlockSpec = Literal["convolution", "global"] | tuple[Literal["local"], int]


@dataclass(frozen=True)
class Loop:
    """Share the blocks and read completed residual groups afresh on each pass."""

    blocks: tuple[BlockSpec, ...]
    passes: int
    read_after: tuple[int, ...]


_CORE = (
    "convolution", ("local", 64), "convolution", "global",
    "convolution", ("local", 128), "convolution", "global",
)


_SCHEDULE = (
    "global", "convolution", "global",
    Loop(_CORE, passes=2, read_after=(2, 4, 6, 8)),
    "convolution", "global", "convolution",
)


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings needed to construct model weights and run inference."""

    context_length: int = 8_192
    embedding_dim: int = 512
    feed_forward_dim: int = 1024
    swiglu_product_limit: float = 2048.0
    block_schedule: tuple[BlockSpec | Loop, ...] = field(default=_SCHEDULE, init=False)
    conv_kernel_size: int = 7
    num_heads: int = 8
    copy_dim: int = field(default=64, init=False)

    def __post_init__(self) -> None:
        if type(self.context_length) is not int or self.context_length < 1:
            raise ValueError("ModelConfig.context_length must be a positive integer.")

    def to_mapping(self) -> dict[str, Any]:
        """Describe the complete architecture in the checkpoint and release format."""
        settings = asdict(self)
        settings.update(feed_forward_type="swiglu", attention_head_gating=True)
        settings["block_schedule"][3].update(widths=(self.embedding_dim,) * len(_CORE), across_passes=False)
        return settings

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any]) -> Self:
        """Require the complete v1.1 architecture, accepting JSON arrays for tuples."""
        def tuples(value):
            if isinstance(value, (list, tuple)):
                return tuple(tuples(item) for item in value)
            if isinstance(value, Mapping):
                return {key: tuples(item) for key, item in value.items()}
            return value

        saved = tuples(settings)
        config = cls(context_length=saved.get("context_length"))
        if config.to_mapping() != saved:
            raise ValueError("Expected Waltzer v1.1 settings with residual reads and a 64-channel copy head.")
        return config


def checkpoint_config(settings: dict) -> ModelConfig:
    """Extract the architecture from flat checkpoint metadata without guessing missing fields."""
    unsupported = {"draft_weight", "future_objective", "token_embedding_dim"}
    if unsupported.intersection(settings) or settings.get("pass_conditioning"):
        raise ValueError("Unsupported experimental Waltzer checkpoint.")
    names = ModelConfig().to_mapping()
    return ModelConfig.from_mapping({name: settings[name] for name in names if name in settings})
