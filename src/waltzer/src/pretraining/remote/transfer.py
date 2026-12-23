"""Transfer one authenticated object at a time without buffering a shard or checkpoint in RAM."""

from base64 import b64encode
from collections.abc import Callable, Iterator
from hashlib import md5, sha256
from http.client import HTTPException
from pathlib import Path
from threading import Event
from urllib.request import Request, urlopen


_CHUNK = 4 * 1024 * 1024


def describe(path: Path) -> dict:
    """Bind an S3 single-part upload to a body and record SHA-256 for future restores."""
    digest = sha256()
    checksum = md5(usedforsecurity=False)  # R2 checks the standard S3 Content-MD5 header.
    with path.open("rb") as source:
        while block := source.read(_CHUNK):
            digest.update(block)
            checksum.update(block)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest(),
            "md5": b64encode(checksum.digest()).decode("ascii")}


def download(path: Path, item: dict, stop: Event | None = None) -> None:
    """Make a file visible only after its length and content match the committed manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        digest = sha256()
        size = 0
        with urlopen(item["url"], timeout=90) as response, temporary.open("wb") as dest:
            while block := response.read(_CHUNK):
                if stop is not None and stop.is_set():
                    raise InterruptedError("Staging stopped")
                size += len(block)
                if size > item["size"]:
                    raise ValueError(f"Oversized R2 object: {path.name}")
                digest.update(block)
                dest.write(block)
        if size != item["size"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"R2 integrity check failed: {path.name}")
        temporary.replace(path)
    except InterruptedError:
        raise
    except (OSError, HTTPException) as error:
        # urllib exceptions can carry the signed URL.
        raise RuntimeError(f"R2 download failed for {path.name}: {type(error).__name__} "
                           f"{getattr(error, 'code', '')}") from None
    finally:
        temporary.unlink(missing_ok=True)


def upload(path: Path, put: dict, progress: Callable[[], None]) -> None:
    """Report actual transfer progress while streaming a length- and checksum-bound PUT."""
    def body() -> Iterator[bytes]:
        with path.open("rb") as source:
            while block := source.read(_CHUNK):
                yield block
                if source.tell() % (8 * _CHUNK) == 0:
                    progress()

    request = Request(put["url"], data=body(), headers=put["headers"], method="PUT")
    try:
        with urlopen(request, timeout=180) as response:
            if response.status != 200:
                raise RuntimeError(f"R2 PUT failed for {path.name}: {response.status}")
    except (OSError, HTTPException) as error:
        raise RuntimeError(f"R2 upload failed for {path.name}: {type(error).__name__} "
                           f"{getattr(error, 'code', '')}") from None
