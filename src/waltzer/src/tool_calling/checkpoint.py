"""Load only current-project checkpoints and replace them atomically."""

from pathlib import Path
import stat

import torch

from shared._checkpoint_io import atomic_save
from shared.config import ModelConfig
from shared.precision import use_bf16

from .batching import TokenBatcher
from .settings import ADAMW_OPTIONS, MICROBATCH_TOKENS, ToolSettings

CHECKPOINT_NAME = "checkpoint.pt"
_FORMAT = "llm-from-scratch/tool-calling-checkpoint"
_VERSION = 4


def _resume_settings(config: ModelConfig, settings: ToolSettings) -> dict:
    """Bind the architecture and settings that affect optimizer updates."""
    return {
        "model": config.to_mapping(),
        "optimizer": {"name": "AdamW", **ADAMW_OPTIONS},
        "precision": "cuda-bf16" if use_bf16() else "cuda-fp16",
        "schedule": "linear-warmup-then-constant",
        "batch_size": settings.batch_size,
        "microbatch_tokens": MICROBATCH_TOKENS,
        "seed": settings.seed,
        "learning_rate": settings.learning_rate,
        "warmup_steps": settings.warmup_steps,
    }


def _floating_tensors(value, path):
    if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from _floating_tensors(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            yield from _floating_tensors(child, f"{path}[{index}]")


def _check_finite(state: dict) -> None:
    checks = {}
    for section in ("model", "optimizer"):
        for name, tensor in _floating_tensors(state[section], section):
            checks.setdefault(tensor.device, []).append((name, torch.isfinite(tensor).all()))
    for values in checks.values():
        if not torch.stack([finite for _, finite in values]).all().item():
            bad = [name for name, finite in values if not finite.item()]
            raise FloatingPointError(f"Non-finite checkpoint state: {', '.join(bad)}.")


def read_checkpoint(path: Path, config: ModelConfig, settings: ToolSettings,
                    identity: dict) -> dict | None:
    """Treat a missing file as fresh, never a present but unusable one."""
    try:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(mode):
            raise ValueError("Expected a regular checkpoint file, not a directory or symlink.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(state, dict) or state.get("format") != _FORMAT
                or type(state.get("version")) is not int or state["version"] != _VERSION):
            raise ValueError("Unsupported checkpoint format; expected a CUDA/fused AdamW checkpoint.")
        if state["inputs"] != identity:
            raise ValueError("Base weights, prepared bundles or source mix differ from this checkpoint.")
        expected = _resume_settings(config, settings)
        saved = state["settings"]
        if saved != expected:
            changed = sorted(key for key in saved.keys() | expected.keys()
                             if saved.get(key) != expected.get(key))
            raise ValueError(f"Checkpoint settings differ: {', '.join(changed)}.")
        step = state["step"]
        if type(step) is not int or step < 1:
            raise ValueError("Invalid completed step in checkpoint.")
        groups = state["optimizer"]["param_groups"]
        if (len(groups) != 1 or any(groups[0].get(key) != value for key, value in ADAMW_OPTIONS.items())
                or groups[0].get("lr") != settings.learning_rate_for_update(step + 1)):
            raise ValueError("Checkpoint optimizer state does not match the fused AdamW recipe.")
        _check_finite(state)
        return state
    except Exception as error:
        raise ValueError(f"Cannot resume {path}: {error} Change ToolConfig.run_dir for a fresh run.") from error


def restore_checkpoint(path: Path, state: dict, model: torch.nn.Module, optimizer: torch.optim.AdamW,
                       scaler: torch.amp.GradScaler, batcher: TokenBatcher, device: torch.device) -> None:
    """Restore update and RNG state before training can replace the checkpoint."""
    try:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        batcher.generator.set_state(state["batch_rng"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    except Exception as error:
        raise ValueError(f"Cannot restore training state from {path}: {error} "
                         "Change ToolConfig.run_dir for a fresh run.") from error


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.AdamW,
                    scaler: torch.amp.GradScaler, batcher: TokenBatcher, config: ModelConfig,
                    settings: ToolSettings, step: int, identity: dict, device: torch.device) -> None:
    """Publish the latest completed state only after validation and a full write."""
    state = {
        "format": _FORMAT,
        "version": _VERSION,
        "step": step,
        "settings": _resume_settings(config, settings),
        "inputs": identity,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "batch_rng": batcher.generator.get_state(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device),
    }
    _check_finite(state)
    atomic_save(path, state)
