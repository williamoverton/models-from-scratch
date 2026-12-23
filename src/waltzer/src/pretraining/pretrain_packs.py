"""Inspect packed pretraining manifests; open batch windows only for training."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
from threading import Event

from model_tokenizer import Tokenizer
import numpy as np
import torch

from .pretrain_citations import cleaned_wikipedia
from .pretrain_mix import SOURCES

_TOKEN_DTYPE = np.dtype("<u2")


class PackedSplit:
    """Index model-sized windows within an ordered set of packed shards."""

    def __init__(self, descriptors: tuple["_Shard", ...], stored_context: int, context_length: int):
        """Index local shards in manifest order, or streamed shards as they become ready."""
        self.descriptors = descriptors
        self.width = stored_context + 1
        self.context_length = context_length
        self.windows_per_row = stored_context // context_length
        self._ready: list[_Shard] = []
        self._ends: list[int] = []
        # Thousands of small R2 shards must not require thousands of open files per GPU.
        self._map = lru_cache(maxsize=32)(_map_shard)

    def __len__(self) -> int:
        """Number of complete model windows available so far."""
        return self._ends[-1] if self._ends else 0

    def open_shard(self, index: int, stop: Event, *, verify_vocab: int | None = None) -> bool:
        """Admit a complete shard. Downloaded files have already passed their SHA-256 check."""
        descriptor = self.descriptors[index]
        try:
            _check_shard(descriptor.path.stat(), descriptor.path, descriptor.rows, self.width)
            if verify_vocab is not None and not _verify_shard(descriptor, stop, verify_vocab):
                return False
        except (OSError, ValueError) as error:
            raise ValueError(f"Invalid pretraining shard {descriptor.path}: {error}") from error
        self._ends.append(len(self) + descriptor.rows * self.windows_per_row)
        self._ready.append(descriptor)
        return True

    def window(self, index: int) -> np.ndarray:
        """Return one zero-copy view, including the final ID needed for the last target."""
        shard = bisect_right(self._ends, index)
        offset = index - (self._ends[shard - 1] if shard else 0)
        row, slot = divmod(offset, self.windows_per_row)
        start = slot * self.context_length
        return self._map(self._ready[shard], self.width)[row, start:start + self.context_length + 1]

    def batch(self, indices: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Adjacent windows share one boundary ID, but no prediction targets."""
        rows = np.empty((len(indices), self.context_length + 1), dtype=np.int64)
        for row, index in zip(rows, indices, strict=True):
            row[:] = self.window(int(index))
        tokens = torch.from_numpy(rows).to(device)
        return tokens[:, :-1], tokens[:, 1:]


@dataclass(frozen=True)
class _Shard:
    path: Path
    rows: int
    sha256: str


def _check_shard(stat_result: os.stat_result, path: Path, rows: int, width: int) -> None:
    if not stat.S_ISREG(stat_result.st_mode):
        raise ValueError(f"Expected a regular shard file: {path}.")
    if stat_result.st_size != rows * width * _TOKEN_DTYPE.itemsize:
        raise ValueError(f"Shard byte length does not match the manifest: {path}.")


def _map_shard(shard: _Shard, width: int) -> np.memmap:
    """Map an immutable shard on first use, rather than on download."""
    return np.memmap(shard.path, dtype=_TOKEN_DTYPE, mode="r", shape=(shard.rows, width))


def _verify_shard(shard: _Shard, stop_event: Event, vocab_size: int) -> bool:
    """Optionally verify the entire local token stream before training."""
    content_hash = sha256()
    with shard.path.open("rb") as stream:
        while not stop_event.is_set() and (chunk := stream.read(1024 * 1024)):
            content_hash.update(chunk)
            if int(np.frombuffer(chunk, dtype=_TOKEN_DTYPE).max()) >= vocab_size:
                raise ValueError(f"Shard contains token IDs outside the tokenizer vocabulary: {shard.path}.")
    if stop_event.is_set():
        return False
    if content_hash.hexdigest() != shard.sha256:
        raise ValueError(f"Shard SHA-256 does not match the manifest: {shard.path}.")
    return True


@dataclass(frozen=True)
class TrainingSplits:
    train: dict[str, PackedSplit]
    validation: dict[str, PackedSplit]


@dataclass(frozen=True)
class PackedBundle:
    tokenizer: Tokenizer
    manifest_sha256: str
    tokenizer_sha256: str
    stored_context: int
    context_length: int
    _splits: dict[str, dict[str, tuple[_Shard, ...]]]
    stream_training: bool

    @property
    def discarded_targets(self) -> int:
        return self.stored_context % self.context_length

    def open_training(self, stop_event: Event, *, verify_shards: bool) -> TrainingSplits | None:
        """Index local files eagerly. A remote stream supplies verified shards on demand."""
        if self.stream_training and verify_shards:
            raise ValueError("A full local scan requires the complete local training pack.")
        splits: dict[str, dict[str, PackedSplit]] = {"train": {}, "validation": {}}
        verify_vocab = self.tokenizer.vocab_size if verify_shards else None
        for source in SOURCES:
            for split, by_source in splits.items():
                data = PackedSplit(self._splits[split][source], self.stored_context, self.context_length)
                by_source[source] = data
                if self.stream_training and split == "train":
                    continue
                for index in range(len(data.descriptors)):
                    if stop_event.is_set() or not data.open_shard(index, stop_event, verify_vocab=verify_vocab):
                        return None
        return TrainingSplits(splits["train"], splits["validation"])


def inspect_bundle(data_dir: Path, fineweb_dir: Path, arxiv_dir: Path, youtube_dir: Path,
                   primeintellect_math_dir: Path, swallow_math_dir: Path, fineweb_edu_dir: Path, stop_event: Event, *,
                   context_length: int, stream_manifest: str | None = None) -> PackedBundle | None:
    """Validate current pack identities and shard descriptors without opening batch data."""
    extra_roots = {
        "fineweb": fineweb_dir.resolve(), "arxiv": arxiv_dir.resolve(), "youtube": youtube_dir.resolve(),
        "primeintellect_math": primeintellect_math_dir.resolve(), "swallow_math": swallow_math_dir.resolve(),
        "fineweb_edu": fineweb_edu_dir.resolve(),
    }
    data_dir = data_dir.resolve()
    manifest_path = data_dir / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if (not isinstance(manifest, dict) or manifest.get("format") != "tool-calling-pretrain-data"
                or type(manifest.get("version")) is not int or manifest["version"] != 1):
            raise ValueError("Expected tool-calling pretraining data format version 1.")
        stored_context = manifest["context_length"]
        if type(stored_context) is not int or stored_context < 1:
            raise ValueError("Expected a positive stored context length.")
        if type(context_length) is not int or context_length < 1:
            raise ValueError("Expected a positive model context length.")
        if context_length > stored_context:
            raise ValueError(
                f"ModelConfig.context_length is {context_length}, but the bundle stores {stored_context}-token windows. "
                "Select a bundle prepared with windows at least as long as the model context."
            )
        tokenizer_path = data_dir / "tokenizer.json"
        tokenizer_hash = manifest["tokenizer_sha256"]
        with tokenizer_path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != tokenizer_hash:
                raise ValueError("Tokenizer SHA-256 does not match the manifest.")
        tokenizer = Tokenizer.load(tokenizer_path)
        vocab_size = tokenizer.vocab_size
        with tokenizer_path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != tokenizer_hash:
                raise ValueError("Tokenizer changed while loading.")
        if vocab_size > np.iinfo(_TOKEN_DTYPE).max + 1:
            raise ValueError("Tokenizer vocabulary does not fit in uint16 shards.")
        eod = manifest["end_of_document_id"]
        if type(eod) is not int or not 0 <= eod < vocab_size:
            raise ValueError("Expected an in-vocabulary end-of-document ID.")
        sources = manifest["sources"]
        if not isinstance(sources, dict) or set(sources) != {"wikipedia", "qa"}:
            raise ValueError("Expected exactly the wikipedia and qa sources in the base bundle.")
        if not cleaned_wikipedia(sources["wikipedia"]):
            raise ValueError("Repack Wikipedia with training citations removed before tokenization.")
        roots = {"wikipedia": data_dir, "qa": data_dir, **extra_roots}
        # Checkpoints bind the hash of concatenated raw manifest digests in schedule source order.
        identity = sha256(sha256(manifest_bytes).digest())
        for source in SOURCES[2:]:
            root = roots[source]
            extra_bytes = (root / "manifest.json").read_bytes()
            extra = json.loads(extra_bytes)
            for field in ("format", "version", "context_length", "tokenizer_sha256", "end_of_document_id"):
                if (not isinstance(extra, dict) or type(extra.get(field)) is not type(manifest[field])
                        or extra[field] != manifest[field]):
                    raise ValueError(f"{source} manifest at {root} differs on {field}.")
            with (root / "tokenizer.json").open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != tokenizer_hash:
                    raise ValueError(f"{source} tokenizer at {root} does not match the base bundle.")
            if not isinstance(extra["sources"], dict) or set(extra["sources"]) != {source}:
                raise ValueError(f"Expected exactly the {source} source in {root}.")
            sources[source] = extra["sources"][source]
            identity.update(sha256(extra_bytes).digest())
        if stream_manifest is not None and identity.hexdigest() != stream_manifest:
            raise ValueError("The staged manifests do not identify the requested training stream.")
        splits: dict[str, dict[str, tuple[_Shard, ...]]] = {"train": {}, "validation": {}}
        seen: set[Path] = set()
        for source in SOURCES:
            root = roots[source]
            for split, by_source in splits.items():
                entries = sources[source][split]
                if not isinstance(entries, list) or not entries:
                    raise ValueError(f"Expected nonempty shard entries for {source} {split}.")
                shards = []
                for entry in entries:
                    if stop_event.is_set():
                        return None
                    name, rows, digest = entry["file"], entry["rows"], entry["sha256"]
                    if not isinstance(name, str) or not name:
                        raise ValueError(f"Invalid shard path for {source} {split}: {name!r}.")
                    relative = Path(name)
                    path = (root / relative).resolve()
                    if (relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root)
                            or path in seen or path.name in ("manifest.json", "tokenizer.json")):
                        raise ValueError(f"Invalid or repeated shard path: {name}.")
                    if type(rows) is not int or rows < 1 or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise ValueError(f"Invalid shard metadata for {name}.")
                    # The controller checked every object size. The worker checks each file on arrival.
                    if split != "train" or stream_manifest is None:
                        _check_shard(path.stat(), path, rows, stored_context + 1)
                    seen.add(path)
                    shards.append(_Shard(path, rows, digest))
                by_source[source] = tuple(shards)
        return PackedBundle(tokenizer, identity.hexdigest(), tokenizer_hash, stored_context, context_length,
                            splits, stream_manifest is not None)
    except (OSError, ValueError, KeyError, TypeError) as error:
        locations = ", ".join(map(str, (data_dir, *extra_roots.values())))
        raise ValueError(f"Invalid pretraining data ({locations}): {error}") from error


class ShuffledRows:
    """Rebuild each source's independent epoch permutation from its seed and epoch."""

    def __init__(self, rows: int, seed: int, source_index: int):
        self.rows = rows
        self.seed = seed
        self.source_index = source_index
        self.epoch = -1
        self.permutation = np.empty(0, dtype=np.int64)

    def take(self, cursor: int, count: int) -> np.ndarray:
        """Take a complete batch even when it straddles one or more epoch boundaries."""
        indices = np.empty(count, dtype=np.int64)
        written = 0
        while written < count:
            epoch, offset = divmod(cursor + written, self.rows)
            if epoch != self.epoch:
                rng = np.random.Generator(np.random.PCG64([self.seed, self.source_index, epoch]))
                self.permutation = rng.permutation(self.rows)
                self.epoch = epoch
            size = min(count - written, self.rows - offset)
            indices[written:written + size] = self.permutation[offset:offset + size]
            written += size
        return indices
