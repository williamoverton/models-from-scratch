"""Stage one verified training pack for every GPU on a fresh fleet host."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

from ..config import PretrainSettings
from ..pretrain_packs import inspect_bundle
from .protocol import ROOTS, send
from .stream import RemoteRows, journal_path
from .worker import Channel, _stage


def main() -> None:
    """Publish shard arrivals independently of GPU startup, training and shutdown."""
    channel = Channel()
    stop = channel.stop
    files = channel.job.pop("downloads")
    training = {path: item for path, item in files.items() if item.get("train")}
    startup = {path: item for path, item in files.items() if path not in training}
    try:
        _stage(startup, sum(item["size"] for item in training.values()), stop)
    except InterruptedError:
        if not stop.is_set():
            raise
        return
    if stop.is_set():
        return
    bundle = inspect_bundle(**{key: Path("data") / root for key, root in ROOTS.items()}, stop_event=stop,
                            context_length=PretrainSettings().model.context_length,
                            stream_manifest=channel.job["manifest"])
    if bundle is None:
        return
    splits = bundle.open_training(stop, verify_shards=False)
    if splits is None:
        return
    # Every scheduled descriptor must have exactly one grant, or the final drain could wait forever.
    root = Path.cwd()
    if len(training) != sum(len(split.descriptors) for split in splits.train.values()):
        raise ValueError("Training download count does not match the staged manifests")
    for split in splits.train.values():
        for shard in split.descriptors:
            name = str(shard.path.relative_to(root))
            if training[name]["sha256"] != shard.sha256:
                raise ValueError(f"Training download digest does not match the staged manifest: {name}")

    manifest = bundle.manifest_sha256
    with journal_path(manifest).open("x", encoding="ascii") as journal, ThreadPoolExecutor(max_workers=12) as pool:
        try:
            rows = RemoteRows(manifest, training, stop, pool, journal=journal)
            if not rows.start(splits.train):
                return
            send(sys.stdout, "ready")
            if rows.finish():
                send(sys.stdout, "complete")
        finally:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
