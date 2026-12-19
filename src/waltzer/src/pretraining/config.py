"""Launch and trainer settings for Waltzer pretraining."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from shared.config import ModelConfig


@dataclass(frozen=True)
class PretrainConfig:
    """Launch settings for pretraining from the workspace root."""

    data_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-wiki-qa-32k-ctx1024")
    fineweb_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-fineweb-32k-ctx1024")
    arxiv_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-arxiv-32k-ctx1024")
    youtube_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-youtube-32k-ctx1024")
    primeintellect_math_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-primeintellect-math-32k-ctx1024")
    swallow_math_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-swallow-math-32k-ctx1024")
    fineweb_edu_dir: Path = Path("/mnt/StorageBox/datasets/pretrain-fineweb-edu-32k-ctx1024")
    run_dir: Path = Path("trained-models/tool-calling/runs/waltzer-v1.1-54m")
    init_from: Path | None = None
    sample_prompt: str = "Nottinghamshire is located in the center of"
    verify_shards: bool = False
    headless: bool = False
    step_delay_seconds: float = 0.0


@dataclass(frozen=True)
class PretrainSettings:
    """Architecture, update schedule, evaluation, and sampling for the pretrainer."""

    model: ModelConfig = ModelConfig()
    batch_size: int = 3
    seed: int = 42
    pretrain_peak_lr: float = 3e-4
    pretrain_final_lr: float = 3e-5
    pretrain_warmup_tokens: int = 4_000_000
    pretrain_decay_end_tokens: int = 200_000_000
    report_interval: int = 100
    eval_interval: int = 500
    eval_batches: int = 20
    checkpoint_interval: int = 200
    sample_temperature: float = 0.9
    pass_conditioning: bool = False
    microbatch_rows: int | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.sample_temperature) or self.sample_temperature <= 0:
            raise ValueError("PretrainSettings.sample_temperature must be finite and positive.")
