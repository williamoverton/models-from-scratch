"""Waltzer architecture shared by training and inference."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal, Self


type BlockSpec = Literal["convolution", "global", "l2-norm", "slots"] | tuple[Literal["local"], int]


@dataclass(frozen=True)
class Loop:
    """Run one shared sequence of ordinary blocks for the given number of passes."""

    blocks: tuple[BlockSpec, ...]
    passes: int

    def __post_init__(self) -> None:
        """Reject empty cores and invalid pass counts."""
        if not self.blocks or type(self.passes) is not int or self.passes < 1:
            raise ValueError("A loop needs at least one block and a positive integer pass count.")


@dataclass(frozen=True)
class Hourglass(Loop):
    """Surround a narrower shared core with two single-use transition blocks."""

    bridge_dim: int
    core_dim: int


@dataclass(frozen=True)
class Pyramid(Loop):
    """Narrow to the centre of each pass and restore the channels in reverse order."""

    widths: tuple[int, ...]


@dataclass(frozen=True)
class BlockReads(Pyramid):
    """Read residual groups at these one-based boundaries on the common channels."""

    read_after: tuple[int, ...]
    across_passes: bool

    def __post_init__(self) -> None:
        """Each group must end after a real block; the last read supplies the output."""
        super().__post_init__()
        if not self.read_after or self.read_after[-1] != len(self.blocks) or any(
            end <= start for start, end in zip((0, *self.read_after), self.read_after)
        ):
            raise ValueError("Use increasing block boundaries ending at the last block.")


@dataclass(frozen=True)
class Parallel(Loop):
    """Run equal-depth paths; each group batches branches of one width."""

    branches: int | tuple[int, ...]
    branch_width: int | tuple[int, ...]
    mix_after: tuple[int, ...]
    read_branches: bool

    @property
    def groups(self) -> tuple[tuple[int, int], ...]:
        """Pair branch counts with their widths in projection order."""
        counts = (self.branches,) if isinstance(self.branches, int) else self.branches
        widths = (self.branch_width,) if isinstance(self.branch_width, int) else self.branch_width
        return tuple(zip(counts, widths, strict=True))

    def __post_init__(self) -> None:
        """Keep every path the same depth and all exchanges inside the core."""
        super().__post_init__()
        if not self.groups or any(n < 2 or (d != 32 and (d <= 0 or d % 64)) for n, d in self.groups):
            raise ValueError("Each group needs at least two branches with width 32 or a multiple of 64.")
        if any(b != "global" and not (isinstance(b, tuple) and b[0] == "local") for b in self.blocks):
            raise ValueError("Parallel paths use local or global attention.")
        if any(not 0 < i < len(self.blocks) for i in self.mix_after):
            raise ValueError("Mix only at interior branch boundaries.")
        if self.read_branches and len(self.blocks) % 4:
            raise ValueError("Branch reads require complete groups of four layers.")


@dataclass(frozen=True)
class Integrated(Parallel):
    """Process the joined paths at full width before the next loop pass."""

    expansion: BlockSpec


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings needed to construct model weights and run inference."""

    context_length: int = 800
    embedding_dim: int = 512
    feed_forward_dim: int = 512*2
    feed_forward_type: Literal["swiglu", "relu"] = "swiglu"
    swiglu_product_limit: float | None = 2048.0
    block_schedule: tuple[BlockSpec | Loop, ...] = (
        "global", "convolution", "global",
        Loop(
            blocks=(
                "convolution", ("local", 64), "convolution", "global",
                "convolution", ("local", 128), "convolution", "global",
            ),
            passes=2,
        ),
        "convolution", "global", "convolution",
    )
    conv_kernel_size: int = 7
    num_heads: int = 8
    attention_head_gating: bool = True
    token_embedding_dim: int | None = None

    def __post_init__(self) -> None:
        """Validate the model's input dimensions."""
        if type(self.context_length) is not int or self.context_length < 1:
            raise ValueError("ModelConfig.context_length must be a positive integer.")
        width = self.token_embedding_dim
        if width is not None and (type(width) is not int or width < 1):
            raise ValueError("ModelConfig.token_embedding_dim must be a positive integer or None.")

    def to_mapping(self) -> dict[str, Any]:
        """Keep the checkpoint settings of unprojected models unchanged."""
        settings = asdict(self)
        if self.token_embedding_dim is None:
            del settings["token_embedding_dim"]
        return settings

    @classmethod
    def from_mapping(cls, settings: Mapping[str, Any]) -> Self:
        """Decode frozen model settings, restoring loop and local-window specifications."""
        def block(spec):
            return tuple(spec) if isinstance(spec, list) else spec

        def layer(spec):
            if not isinstance(spec, Mapping):
                return block(spec)
            fields = dict(spec, blocks=tuple(block(item) for item in spec["blocks"]))
            if "branches" in fields:
                fields.update(branches=block(fields["branches"]), branch_width=block(fields["branch_width"]),
                              mix_after=tuple(fields["mix_after"]))
                if "expansion" in fields:
                    return Integrated(**dict(fields, expansion=block(fields["expansion"])))
                return Parallel(**fields)
            if "bridge_dim" in fields:
                return Hourglass(**fields)
            if "read_after" in fields:
                return BlockReads(**dict(fields, widths=tuple(fields["widths"]),
                                         read_after=tuple(fields["read_after"])))
            if "widths" in fields:
                return Pyramid(**dict(fields, widths=tuple(fields["widths"])))
            return Loop(**fields)

        schedule = tuple(layer(spec) for spec in settings["block_schedule"])
        return cls(**dict(settings, block_schedule=schedule))
