"""Settings and line-delimited messages shared by the controller and one GPU worker."""

from dataclasses import asdict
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


def settings(model: str) -> PretrainSettings:
    """Use the four-row, warmup-and-hold recipe measured on modern GPUs."""
    return PretrainSettings(model=MODELS[model], batch_size=4, eval_batches=15,
                            pretrain_peak_lr=6e-4, pretrain_decay_end_tokens=None,
                            checkpoint_interval=2500, eval_interval=5000, report_interval=100)


def recipe(model: str, pack: str) -> dict:
    """Pin the model, source mix and schedule, not the host's random row draws."""
    config = settings(model)
    spec = {**asdict(config), "model": config.model.to_mapping()}
    return json.loads(json.dumps({"candidate": model, "pack": pack, "settings": spec, "mix": MIX}))


_write_lock = Lock()


def send(pipe: TextIO, kind: str, **fields) -> None:
    """Keep each trainer or uploader event intact. Never log the signed URLs."""
    line = json.dumps({"kind": kind, **fields}, allow_nan=False, separators=(",", ":")) + "\n"
    with _write_lock:
        pipe.write(line)
        pipe.flush()
