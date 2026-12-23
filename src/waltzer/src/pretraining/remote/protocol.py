"""Settings and line-delimited messages shared by the controller and training workers."""

from dataclasses import asdict, replace
import json
from threading import Lock
from typing import TextIO

from shared.config import ModelConfig

from ..config import PACK_CONTEXT, PretrainConfig, PretrainSettings
from ..pretrain_mix import MIX


PACK_ROOT = f"packs/32k-ctx{PACK_CONTEXT}"
PACK = f"{PACK_ROOT}/c803c30ab3f6923aa2298bc53d93f32d49406a3eb681d40082d17aeca7b65c38"
DEFAULT_CONTEXT = ModelConfig().context_length
DEFAULT_BATCH = 1
HISTORY = "pretrain-metrics.sqlite3"
# One root supplies both Wikipedia and Q&A. The order is part of the pack identity.
ROOTS = {name: path.name for name, path in PretrainConfig().pack_dirs().items()}


def settings(interval: int | None = None, *, global_batch: int = DEFAULT_BATCH,
             context_length: int = DEFAULT_CONTEXT) -> PretrainSettings:
    """Set the rows per Adam update and align fleet recovery with complete local rounds."""
    if type(context_length) is not int or not 1 <= context_length <= PACK_CONTEXT:
        raise ValueError(f"--context-length must be between 1 and {PACK_CONTEXT}")
    config = PretrainSettings(model=ModelConfig(context_length=context_length), batch_size=global_batch,
                              pretrain_peak_lr=6e-4, pretrain_decay_end_tokens=None,
                              checkpoint_interval=2500, eval_interval=5000, report_interval=100)
    if interval is None:
        return config

    def align(steps: int) -> int:
        return ((steps + interval - 1) // interval) * interval

    return replace(config, eval_interval=align(config.eval_interval),
                   checkpoint_interval=align(5 * config.checkpoint_interval))


def recipe(pack: str, interval: int | None = None, *, global_batch: int = DEFAULT_BATCH,
           context_length: int = DEFAULT_CONTEXT) -> dict:
    """Pin the global update recipe, not the host topology or random row draws."""
    config = settings(interval, global_batch=global_batch, context_length=context_length)
    spec = {**asdict(config), "model": config.model.to_mapping(), "eval_batches": config.eval_batches}
    # This storage ID is part of the exact recipe compared on R2 resume.
    return json.loads(json.dumps({"candidate": "read-copy", "pack": pack, "settings": spec, "mix": MIX}))


_write_lock = Lock()


def send(pipe: TextIO, kind: str, **fields) -> None:
    """Serialize checkpoint and training messages on the same JSON channel."""
    line = json.dumps({"kind": kind, **fields}, allow_nan=False, separators=(",", ":")) + "\n"
    with _write_lock:
        pipe.write(line)
        pipe.flush()
