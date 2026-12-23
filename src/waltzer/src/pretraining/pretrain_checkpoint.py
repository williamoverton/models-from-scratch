"""Read and publish pretraining v1 checkpoints, including optional DiLoCo state."""

from dataclasses import dataclass
from logging import Logger
from math import isfinite
from pathlib import Path
import stat

import torch

from shared._checkpoint_io import atomic_save
from shared.config import ModelConfig, checkpoint_config
from shared.model import LanguageModel

from .config import PretrainSettings
from .pretrain_mix import MIX, SOURCES, current_cursor
from .pretrain_packs import PackedBundle

LATEST = "pretrain-latest.pt"
BEST = "pretrain-best.pt"
_FORMAT = "llm-from-scratch/tool-calling-pretrain"
_VERSION = 1
_OPTIMIZER = "fused-adamw"
# Legacy combined-config field retained only in the v1 wire format.
_V1_LEARNING_RATE = 0.001


@dataclass
class Progress:
    """Counters describe committed Adam updates; skipped attempts never consume rows."""

    step: int = 0
    completed_tokens: int = 0
    overflow_skips: int = 0
    validated_step: int = 0
    best_step: int = 0
    best_loss: float | None = None
    last_loss: float = 0.0


def make_metadata(config: PretrainSettings, bundle: PackedBundle) -> dict:
    """Bind model, data, and cursor settings to the current run."""
    settings = {
        **config.model.to_mapping(),
        "batch_size": config.batch_size,
        "seed": config.seed,
        "learning_rate": _V1_LEARNING_RATE,
        "pretrain_peak_lr": config.pretrain_peak_lr,
        "pretrain_final_lr": config.pretrain_final_lr,
        "pretrain_warmup_tokens": config.pretrain_warmup_tokens,
        "eval_interval": config.eval_interval,
        "eval_batches": config.eval_batches,
        "checkpoint_interval": config.checkpoint_interval,
        "pretrain_token_budget": config.pretrain_decay_end_tokens,
    }
    metadata = {
        "format": _FORMAT,
        "version": _VERSION,
        "optimizer": _OPTIMIZER,
        "settings": settings,
        "manifest_sha256": bundle.manifest_sha256,
        "mix": MIX,
        "mix_start_step": 0,
        "mix_offsets": dict.fromkeys(SOURCES, 0),
        "tokenizer_sha256": bundle.tokenizer_sha256,
        "vocab_size": bundle.tokenizer.vocab_size,
    }
    if bundle.discarded_targets:
        # Bind truncated layouts without changing resume identity for exact splits.
        metadata["discarded_targets_per_row"] = bundle.discarded_targets
    return metadata


def initialize_weights(path: Path, metadata: dict, model: LanguageModel, log: Logger) -> None:
    """Load only compatible weights from a latest or best pretraining checkpoint."""
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        source = saved["metadata"]
        if (saved["kind"] not in ("latest", "best")
                or (source["format"], source["version"]) != (metadata["format"], metadata["version"])):
            raise ValueError("Unsupported pretraining checkpoint format.")
        if source["tokenizer_sha256"] != metadata["tokenizer_sha256"]:
            raise ValueError("Checkpoint tokenizer differs from the prepared bundle.")
        _check_model(source, checkpoint_config(metadata["settings"]))
        model.load_state_dict(saved["model"], strict=True)
    except Exception as error:
        raise ValueError(f"Cannot initialize weights from {path}: {error}") from error
    log.info("Initialized model weights from %s. Starting at step 0 with fresh optimizer state.", path)


def _latest_metadata(saved: dict, bundle: PackedBundle) -> dict:
    metadata = saved["metadata"]
    if (saved["kind"] != "latest" or metadata["format"] != _FORMAT or metadata["version"] != _VERSION
            or metadata["tokenizer_sha256"] != bundle.tokenizer_sha256
            or metadata["vocab_size"] != bundle.tokenizer.vocab_size):
        raise ValueError("Checkpoint format or prepared bundle differs.")
    return metadata


def _check_model(metadata: dict, model: ModelConfig) -> None:
    """Reject changes even when the new architecture accepts the same tensors."""
    if checkpoint_config(metadata["settings"]) != model:
        raise ValueError("Checkpoint architecture or context length differs from this run.")


def _check_layout(metadata: dict, bundle: PackedBundle) -> None:
    if metadata["settings"]["context_length"] != bundle.context_length:
        raise ValueError("Cannot resume after changing ModelConfig.context_length.")
    if metadata.get("discarded_targets_per_row") != (bundle.discarded_targets or None):
        raise ValueError("Cannot resume after changing the pretraining window layout.")


def restore_latest(path: Path, metadata: dict, bundle: PackedBundle, model: LanguageModel,
                   optimizer: torch.optim.AdamW, scaler: torch.amp.GradScaler,
                   device: torch.device) -> tuple[Progress, dict, torch.Tensor | None] | None:
    """Restore a current-mix checkpoint, or start fresh if it is missing."""
    try:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(mode):
            raise ValueError("Expected a regular checkpoint file.")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        previous = _latest_metadata(saved, bundle)
        if previous.get("diloco_interval") != metadata.get("diloco_interval"):
            raise ValueError("Cannot change DiLoCo mode or merge interval on resume.")
        momentum = saved.get("outer_momentum")
        if "diloco_interval" in metadata:
            numel = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if (not isinstance(momentum, torch.Tensor) or momentum.dtype != torch.float32
                    or momentum.shape != (numel,) or not momentum.is_contiguous()):
                raise ValueError("Missing or invalid DiLoCo outer momentum.")
        elif "outer_momentum" in saved:
            raise ValueError("Cannot resume DiLoCo state in single-worker training.")
        if previous.get("optimizer") != _OPTIMIZER:
            raise ValueError("Checkpoint does not use fused AdamW; set PretrainConfig.init_from to load weights only.")
        _check_layout(previous, bundle)
        _check_model(previous, checkpoint_config(metadata["settings"]))
        # The saved step fixes the source schedule and, locally, the shuffled row cursor.
        for name in ("batch_size", "seed"):
            if previous["settings"][name] != metadata["settings"][name]:
                raise ValueError(f"Cannot preserve the data cursor after changing {name}.")
        for name in ("pretrain_peak_lr", "pretrain_final_lr", "pretrain_warmup_tokens", "pretrain_token_budget"):
            if previous["settings"][name] != metadata["settings"][name]:
                raise ValueError(f"Cannot resume with a changed pretraining schedule ({name}).")
        if "completed_tokens" not in saved["progress"]:
            raise ValueError("Checkpoint lacks the supervised target count; use init_from for weights only.")
        progress = Progress(**saved["progress"])
        if (any(type(value) is not int or value < 0 for value in
                (progress.step, progress.completed_tokens, progress.overflow_skips,
                 progress.validated_step, progress.best_step))
                or not progress.step <= progress.completed_tokens <= (
                    progress.step * metadata["settings"]["batch_size"] * bundle.context_length)
                or not progress.best_step <= progress.validated_step <= progress.step
                or (progress.best_step == 0) != (progress.best_loss is None)
                or (progress.best_loss is not None and not isfinite(progress.best_loss))
                or not isfinite(progress.last_loss)):
            raise ValueError("Invalid checkpoint counters or loss.")
        metadata["mix_start_step"], metadata["mix_offsets"] = current_cursor(
            previous, progress.step, bundle.manifest_sha256,
        )
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        # BF16 runs have no scale state. Switching to FP16 starts a fresh scale.
        if scaler.is_enabled() and saved["scaler"]:
            scaler.load_state_dict(saved["scaler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
        return progress, previous, momentum
    except Exception as error:
        raise ValueError(f"Cannot resume {path}: {error} For a fresh start, change PretrainConfig.run_dir.") from error


def read_preview_weights(path: Path, bundle: PackedBundle, model: ModelConfig) -> tuple[dict[str, torch.Tensor], int]:
    """Check that the latest checkpoint matches the inspected packs before sampling."""
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        metadata = _latest_metadata(saved, bundle)
        _check_layout(metadata, bundle)
        _check_model(metadata, model)
        step = saved["progress"]["step"]
        current_cursor(metadata, step, bundle.manifest_sha256)
        return saved["model"], step
    except Exception as error:
        raise ValueError(f"Cannot preview {path}: {error}") from error


def write_latest(path: Path, metadata: dict, progress: dict, model: LanguageModel,
                 optimizer: torch.optim.AdamW, scaler: torch.amp.GradScaler, device: torch.device,
                 *, outer_momentum: torch.Tensor | None = None) -> None:
    """Commit model, optimizer, scaler, RNGs, and derived cursor inputs together."""
    atomic_save(path, {
        "kind": "latest", "metadata": metadata, "progress": progress,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device),
        **({"outer_momentum": outer_momentum} if outer_momentum is not None else {}),
    })


def write_best(path: Path, metadata: dict, progress: Progress, model: LanguageModel) -> None:
    """Publish fine-tunable weights with their architecture and tokenizer identities."""
    atomic_save(path, {
        "kind": "best", "metadata": metadata, "step": progress.best_step,
        "validation_loss": progress.best_loss, "model": model.state_dict(),
    })
