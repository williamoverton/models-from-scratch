"""Settings and line-delimited messages shared by the controller and one GPU worker."""

from dataclasses import asdict, replace
import json
from threading import Lock
from typing import TextIO

from shared.config import MODELS
from ..config import PretrainConfig, PretrainSettings
from ..pretrain_mix import MIX, SOURCES


PACK = "packs/32k-ctx1024/12f69c81fda0da23d2fb8ace4881c47149734504ab21ef87033b32ef14e0d1aa"
HISTORY = "pretrain-metrics.sqlite3"
# One root supplies both Wikipedia and Q&A. The order is part of the pack identity.
ROOTS = {name: getattr(PretrainConfig(), name).name for name in ("data_dir", *(f"{s}_dir" for s in SOURCES[2:]))}


def settings(model: str, interval: int | None = None) -> PretrainSettings:
    """Align distributed reporting, validation and recovery with complete local rounds."""
    config = PretrainSettings(model=MODELS[model], batch_size=4, eval_batches=15,
                              pretrain_peak_lr=6e-4, pretrain_decay_end_tokens=None,
                              checkpoint_interval=2500, eval_interval=5000, report_interval=100)
    if interval is None:
        return config

    def align(steps: int) -> int:
        return ((steps + interval - 1) // interval) * interval

    return replace(config, eval_interval=align(config.eval_interval),
                   checkpoint_interval=align(5 * config.checkpoint_interval))


def recipe(model: str, pack: str, interval: int | None = None) -> dict:
    """Pin the model, source mix and schedule, not the host's random row draws."""
    config = settings(model, interval)
    spec = {**asdict(config), "model": config.model.to_mapping()}
    return json.loads(json.dumps({"candidate": model, "pack": pack, "settings": spec, "mix": MIX}))


_write_lock = Lock()


def send(pipe: TextIO, kind: str, **fields) -> None:
    """Serialize checkpoint and training messages on the same JSON channel."""
    line = json.dumps({"kind": kind, **fields}, allow_nan=False, separators=(",", ":")) + "\n"
    with _write_lock:
        pipe.write(line)
        pipe.flush()
