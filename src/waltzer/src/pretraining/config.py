"""Launch and trainer settings for Waltzer pretraining."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from shared.config import ModelConfig

from .pretrain_mix import SOURCES


PACK_CONTEXT = 32_768
PROBE_DATA = Path("trained-models/waltzer-rd-20261218")


@dataclass(frozen=True)
class PretrainConfig:
    """Launch settings for pretraining from the workspace root."""

    data_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-wiki-qa-32k-ctx{PACK_CONTEXT}")
    fineweb_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-fineweb-32k-ctx{PACK_CONTEXT}")
    arxiv_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-arxiv-32k-ctx{PACK_CONTEXT}")
    youtube_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-youtube-32k-ctx{PACK_CONTEXT}")
    primeintellect_math_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-primeintellect-math-32k-ctx{PACK_CONTEXT}")
    swallow_math_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-swallow-math-32k-ctx{PACK_CONTEXT}")
    fineweb_edu_dir: Path = Path(f"/mnt/StorageBox/datasets/pretrain-fineweb-edu-32k-ctx{PACK_CONTEXT}")
    run_dir: Path = Path("trained-models/waltzer/runs/waltzer-v1.1-54M-base-ctx8192")
    init_from: Path | None = None
    sample_prompt: str = "Nottinghamshire is located in the center of"
    verify_shards: bool = False
    headless: bool = False
    gpus: int = 1
    step_delay_seconds: float = 0.0

    def pack_dirs(self) -> dict[str, Path]:
        """Locate the shared Wikipedia/Q&A pack and one pack per additional source."""
        paths = {"data_dir": self.data_dir}
        for source in SOURCES[2:]:
            name = f"{source}_dir"
            paths[name] = getattr(self, name)
        return paths


def validation_windows(context_length: int) -> int:
    """Keep a fixed per-source token budget at long contexts, leaving text for quality probes."""
    return min(60, max(1, 60 * 1024 // context_length))


@dataclass(frozen=True)
class PretrainSettings:
    """Architecture, update schedule, evaluation, and sampling for the pretrainer."""

    model: ModelConfig = ModelConfig()
    batch_size: int = 1  # Global windows per optimizer update, not windows per GPU.
    seed: int = 42
    pretrain_peak_lr: float = 3e-4
    pretrain_final_lr: float = 3e-5
    pretrain_warmup_tokens: int = 4_000_000
    pretrain_decay_end_tokens: int | None = 200_000_000
    report_interval: int = 100
    eval_interval: int = 500
    checkpoint_interval: int = 200
    sample_temperature: float = 0.9

    @property
    def eval_batch_size(self) -> int:
        """Bound validation memory on GPU zero even when the training batch spans many GPUs."""
        return min(4, self.batch_size, max(1, 4096 // self.model.context_length))

    @property
    def eval_batches(self) -> int:
        """Include a final partial batch when the fixed sample doesn't divide evenly."""
        return (validation_windows(self.model.context_length) + self.eval_batch_size - 1) // self.eval_batch_size

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or min(
                self.batch_size, self.report_interval, self.eval_interval, self.checkpoint_interval) <= 0:
            raise ValueError("Batch sizes and training intervals must be positive.")
        if self.pretrain_warmup_tokens < 0 or (self.pretrain_decay_end_tokens is not None
                                              and self.pretrain_decay_end_tokens <= self.pretrain_warmup_tokens):
            raise ValueError("Warmup must be nonnegative and finish before the decay endpoint.")
        if not isfinite(self.pretrain_peak_lr) or not 0 <= self.pretrain_final_lr <= self.pretrain_peak_lr:
            raise ValueError("Expected finite learning rates with 0 <= final <= peak.")
        if not isfinite(self.sample_temperature) or self.sample_temperature <= 0:
            raise ValueError("PretrainSettings.sample_temperature must be finite and positive.")
