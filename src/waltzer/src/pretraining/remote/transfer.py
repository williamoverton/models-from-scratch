"""Transfer one authenticated object at a time without buffering a shard or checkpoint in RAM."""

from base64 import b64encode
from collections.abc import Callable, Iterator
from contextlib import closing
from hashlib import md5, sha256
from http.client import HTTPException, IncompleteRead
import logging
from pathlib import Path
from socket import EAI_AGAIN, gaierror
from ssl import SSLEOFError
from threading import Event
from time import sleep
from urllib.error import HTTPError, URLError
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


class InterruptedDownload(RuntimeError):
    """A transient GET failure for which a fresh download is safe."""


def _blocks(url: str, name: str) -> Iterator[bytes]:
    """Classify only network errors, never local writes or manifest mismatches."""
    try:
        with urlopen(url, timeout=90) as response:
            while block := response.read(_CHUNK):
                yield block
            # A bounded HTTPResponse.read can return EOF before Content-Length.
            if response.length:
                raise IncompleteRead(b"", response.length)
    except (OSError, HTTPException) as error:
        # Never propagate an exception message containing a signed URL.
        if isinstance(error, HTTPError):
            error.close()
            temporary = error.code in {408, 429, 500, 502, 503, 504}
            reason = f"HTTP {error.code}"
        else:
            cause = error.reason if isinstance(error, URLError) else error
            temporary = (isinstance(cause, (TimeoutError, ConnectionError, SSLEOFError, IncompleteRead))
                         or isinstance(cause, gaierror) and cause.errno == EAI_AGAIN)
            reason = type(cause).__name__
        failure = InterruptedDownload if temporary else RuntimeError
        raise failure(f"R2 download failed for {name}: {reason}") from None


def download(path: Path, item: dict, stop: Event | None = None) -> None:
    """Make a file visible only after its length and content match the committed manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    for delay in (0, 1, 3):
        if stop is not None:
            if stop.wait(delay):
                raise InterruptedError("Staging stopped")
        elif delay:
            sleep(delay)

        # A new GET starts at byte zero, with an empty file and a new digest.
        digest = sha256()
        size = 0
        try:
            with temporary.open("wb") as dest, closing(_blocks(item["url"], path.name)) as blocks:
                for block in blocks:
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
            return
        except InterruptedDownload as error:
            if delay == 3:
                raise
            logging.warning("%s; retrying from byte zero", error)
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
