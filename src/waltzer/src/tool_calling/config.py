"""Launch settings for Waltzer post-training."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .tool_base import DEFAULT_BASE_DIR


@dataclass(frozen=True)
class ToolConfig:
    """Launch settings for fine-tuning from the workspace root."""

    data_dir: Path = Path("datasets/tool-calling-bundle-v3-32k")
    qa_dir: Path | None = None
    run_dir: Path = Path("trained-models/waltzer/runs/w11-8k-01-tools")
    base_dir: Path = DEFAULT_BASE_DIR
    headless: bool = False
    step_delay_seconds: float = 0.0

    def __post_init__(self) -> None:
        """Reject invalid pacing before opening a run."""
        if not isfinite(self.step_delay_seconds) or self.step_delay_seconds < 0:
            raise ValueError("ToolConfig.step_delay_seconds must be finite and nonnegative.")
