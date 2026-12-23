"""Waltzer architecture shared by training and inference."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal, Self


type BlockSpec = Literal["convolution", "global"] | tuple[Literal["local"], int]


@dataclass(frozen=True)
class Loop:
    """The frozen release runs the same blocks without residual reads."""

    blocks: tuple[BlockSpec, ...]
    passes: int


@dataclass(frozen=True)
class BlockReads(Loop):
    """Read the input and completed residual groups independently on each pass."""

    read_after: tuple[int, ...]


_CORE = (
    "convolution", ("local", 64), "convolution", "global",
    "convolution", ("local", 128), "convolution", "global",
)


def _schedule(loop: Loop) -> tuple[BlockSpec | Loop, ...]:
    return ("global", "convolution", "global", loop, "convolution", "global", "convolution")


_RELEASE = _schedule(Loop(_CORE, passes=2))
_READS = _schedule(BlockReads(_CORE, passes=2, read_after=(2, 4, 6, 8)))


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings needed to construct model weights and run inference."""

    context_length: int = 1024
    embedding_dim: int = 512
    feed_forward_dim: int = 1024
    swiglu_product_limit: float = 2048.0
    block_schedule: tuple[BlockSpec | Loop, ...] = _READS
    conv_kernel_size: int = 7
    num_heads: int = 8
    copy_dim: int | None = None

    def __post_init__(self) -> None:
        if type(self.context_length) is not int or self.context_length < 1:
            raise ValueError("ModelConfig.context_length must be a positive integer.")
        if self.block_schedule not in (_READS, _RELEASE):
            raise ValueError("Unsupported Waltzer block schedule.")
        if self.copy_dim is not None and (self.block_schedule != _READS or self.copy_dim != 64):
            raise ValueError("Only read-copy uses a 64-channel pointer.")

    def to_mapping(self) -> dict[str, Any]:
        """Keep the original finalist and frozen release checkpoint identities."""
        settings = asdict(self)
        settings.update(feed_forward_type="swiglu", attention_head_gating=True)
        if self.copy_dim is None:
            del settings["copy_dim"]
        if self.block_schedule == _READS:
            settings["block_schedule"][3].update(widths=(self.embedding_dim,) * len(_CORE), across_passes=False)
        return settings

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any]) -> Self:
        """Match complete architectures, allowing JSON lists in place of checkpoint tuples."""
        def tuples(value):
            if isinstance(value, (list, tuple)):
                return tuple(tuples(item) for item in value)
            if isinstance(value, Mapping):
                return {key: tuples(item) for key, item in value.items()}
            return value

        saved = tuples(settings)
        for schedule in (_READS, _RELEASE):
            if schedule == _RELEASE and "copy_dim" in saved:
                continue
            config = cls(context_length=saved.get("context_length"), block_schedule=schedule,
                         copy_dim=saved.get("copy_dim"))
            if config.to_mapping() == saved:
                return config
        raise ValueError("Expected read-base, read-copy or frozen Waltzer release settings.")


MODELS = {"read-base": ModelConfig(), "read-copy": ModelConfig(copy_dim=64)}


def checkpoint_config(settings: dict) -> ModelConfig:
    """Extract the architecture from flat checkpoint metadata without guessing missing fields."""
    unsupported = {"draft_weight", "future_objective", "token_embedding_dim"}
    if unsupported.intersection(settings) or settings.get("pass_conditioning"):
        raise ValueError("Unsupported experimental Waltzer checkpoint.")
    names = MODELS["read-copy"].to_mapping().keys()
    return ModelConfig.from_mapping({name: settings[name] for name in names if name in settings})
