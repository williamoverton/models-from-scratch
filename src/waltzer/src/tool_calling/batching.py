"""Validate one prepared bundle and batch complete assistant-masked interactions."""

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
from random import Random
from threading import Event
from typing import overload

from model_tokenizer import Tokenizer
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence

from .framing import CONTROL_TOKENS
from .prepare_data import ENCODED_SCHEMA, MANIFEST_FORMAT, MANIFEST_VERSION
from .tool_base import ToolBase

IGNORE_TARGET = -100
_ROW_GROUP_CACHE_SIZE = 16
DIRECT_ANSWER_PERCENT = 5
_DIRECT_ANSWER_EVAL_ROWS = 128


@dataclass(frozen=True)
class Record:
    """Aligned token IDs and mask with the generating schema's ID."""

    tokens: torch.Tensor
    mask: torch.Tensor
    schema_id: str


@dataclass(frozen=True)
class BundleManifest:
    """Validated tokenizer and split metadata, bound by the manifest digest."""

    tokenizer: Tokenizer
    digest: str
    context_length: int
    splits: dict
    source: str | None


def _object(data: bytes, path: Path) -> dict:
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return value


def _assistant_mask_matches(tokens: list[int], mask: list[bool], boundaries: dict[int, str]) -> bool:
    """Check that only framed assistant payload and the document end are supervised."""
    preceding = None
    expected = False
    for index, (token, active) in enumerate(zip(tokens, mask)):
        boundary = boundaries.get(token)
        if boundary is None:
            if active != expected:
                return False
            continue
        if boundary == "<ASSISTANT>":
            if active or preceding not in (
                None, "<TOOL_END>", "<USER>", "<TOOL_RESULT_END>", "<ASSISTANT>", "<EXECUTE>",
            ):
                return False
            expected = True
        elif boundary == "<TOOL_CALL>":
            if not active or preceding != "<ASSISTANT>":
                return False
        elif boundary == "<EXECUTE>":
            if not active or preceding != "<TOOL_CALL>":
                return False
        elif boundary == "<END_OF_DOCUMENT>":
            if not active or index != len(tokens) - 1:
                return False
        else:
            if active:
                return False
            expected = False
        preceding = boundary
    return True


def _file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class _ParquetRecords(Sequence[Record]):
    """Keep row IDs in footer order and decode only requested rows."""

    def __init__(self, split: pq.ParquetFile, path: Path, count: int, max_tokens: int,
                 tokenizer: Tokenizer):
        self._split = split
        self._path = path
        self._max_tokens = max_tokens
        self._vocab_size = tokenizer.vocab_size
        controls = tokenizer.control_token_ids
        self._eod = controls["<END_OF_DOCUMENT>"]
        self._boundaries = {token: marker for marker, token in controls.items() if marker != "<DELIMETER>"}
        self._ends: list[int] = []
        footer = split.metadata
        end = 0
        for group in range(footer.num_row_groups):
            end += footer.row_group(group).num_rows
            self._ends.append(end)
        if end != count:
            raise ValueError(f"Encoded split row groups do not match manifest: {path}.")
        self._groups: OrderedDict[int, pa.Table] = OrderedDict()

    def __len__(self) -> int:
        return self._ends[-1]

    @overload
    def __getitem__(self, index: int) -> Record: ...

    @overload
    def __getitem__(self, index: slice) -> list[Record]: ...

    def __getitem__(self, index: int | slice) -> Record | list[Record]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        group = bisect_right(self._ends, index)
        start = self._ends[group - 1] if group else 0
        offset = index - start
        try:
            table = self._groups.get(group)
            if table is None:
                if len(self._groups) == _ROW_GROUP_CACHE_SIZE:
                    self._groups.popitem(last=False)
                table = self._split.read_row_group(group)
                if table.num_rows != self._ends[group] - start:
                    raise ValueError(f"Unexpected row count in {self._path} row group {group}.")
                self._groups[group] = table
            else:
                self._groups.move_to_end(group)
            tokens = table.column(0)[offset].as_py()
            mask = table.column(1)[offset].as_py()
            schema_id = table.column(2)[offset].as_py()
        except pa.ArrowException as error:
            raise ValueError(f"Invalid Parquet split {self._path}: {error}") from error

        if not (
            isinstance(tokens, list) and isinstance(mask, list)
            and 2 <= len(tokens) <= self._max_tokens and len(tokens) == len(mask)
            and all(type(token) is int and 0 <= token < self._vocab_size for token in tokens)
            and all(type(value) is bool for value in mask)
            and not mask[0] and mask[-1] and tokens[-1] == self._eod
            and _assistant_mask_matches(tokens, mask, self._boundaries)
            and isinstance(schema_id, str) and schema_id
        ):
            raise ValueError(
                f"Invalid encoded record at {self._path}:{index + 1}: "
                f"invalid tokens, assistant mask, or schema ID (split limit {self._max_tokens})."
            )
        return Record(torch.tensor(tokens, dtype=torch.long),
                      torch.tensor(mask, dtype=torch.bool), schema_id)

    def close(self) -> None:
        self._groups.clear()


def _open_split(stack: ExitStack, path: Path, metadata: dict, tokenizer: Tokenizer,
                stop_event: Event) -> _ParquetRecords | None:
    if stop_event.is_set():
        return None
    stream = stack.enter_context(path.open("rb"))
    try:
        split = pq.ParquetFile(stream)
        stack.callback(split.close, force=True)
        if not split.schema_arrow.equals(ENCODED_SCHEMA):
            raise ValueError(f"Unexpected encoded split schema: {path}.")
        count = metadata["records"]
        if type(count) is not int or count < 1 or split.metadata.num_rows != count:
            raise ValueError(f"Encoded split row count does not match manifest: {path}.")
        records = _ParquetRecords(split, path, count, metadata["max_tokens"], tokenizer)
        stack.callback(records.close)
        return records
    except pa.ArrowException as error:
        raise ValueError(f"Invalid Parquet split {path}: {error}") from error


def _read_validation(directory: Path, manifest: BundleManifest, stop_event: Event) -> list[Record] | None:
    with ExitStack() as stack:
        records = _open_split(stack, directory / "validation.parquet", manifest.splits["validation"],
                              manifest.tokenizer, stop_event)
        if records is None:
            return None
        # Keep the full Stack Exchange holdout on disk; diagnostics use a fixed sample.
        indices = range(len(records))
        if manifest.source is not None and len(records) > _DIRECT_ANSWER_EVAL_ROWS:
            indices = sorted(Random(42).sample(indices, _DIRECT_ANSWER_EVAL_ROWS))
        validation = []
        for index in indices:
            if stop_event.is_set():
                return None
            validation.append(records[index])
        return validation


def read_bundle_manifest(directory: Path, base: ToolBase) -> BundleManifest:
    """Bind training and resume to the selected Base's tokenizer."""
    manifest_path = directory / "manifest.json"
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = _object(manifest_bytes, manifest_path)
        if (manifest.get("format") != MANIFEST_FORMAT
                or type(manifest.get("version")) is not int
                or manifest["version"] != MANIFEST_VERSION):
            raise ValueError(f"Unsupported data format or version: {manifest_path}.")
        context = manifest["context_length"]
        if type(context) is not int or context <= 0:
            raise ValueError(f"Invalid context length: {manifest_path}.")

        splits = manifest["splits"]
        for name in ("train", "validation"):
            maximum = splits[name]["max_tokens"]
            if type(maximum) is not int or not 2 <= maximum <= context:
                raise ValueError(f"Invalid {name} max_tokens in {manifest_path}: expected 2..{context}.")

        tokenizer_path = directory / "tokenizer.json"
        tokenizer_hash = manifest["tokenizer_sha256"]
        if tokenizer_hash != base.tokenizer_sha256:
            raise ValueError(f"Prepared tokenizer differs from the tokenizer in {base.directory}.")
        if _file_hash(tokenizer_path) != tokenizer_hash:
            raise ValueError(f"Tokenizer digest does not match manifest: {tokenizer_path}.")
        try:
            tokenizer = Tokenizer.load(tokenizer_path)
        except ValueError as error:
            raise ValueError(f"Invalid tokenizer {tokenizer_path}: {error}") from error
        if _file_hash(tokenizer_path) != tokenizer_hash:
            raise ValueError(f"Tokenizer changed while loading: {tokenizer_path}.")
        control_ids = manifest["control_token_ids"]
        if (not isinstance(control_ids, dict) or any(type(i) is not int for i in control_ids.values())
                or control_ids != tokenizer.control_token_ids or set(control_ids) != set(CONTROL_TOKENS)
                or control_ids["<END_OF_DOCUMENT>"] != base.eod_token_id
                or tokenizer.vocab_size != base.vocab_size):
            raise ValueError(f"Tokenizer control map does not match the prepared format: {tokenizer_path}.")

        return BundleManifest(tokenizer, sha256(manifest_bytes).hexdigest(), context, splits,
                              manifest.get("source"))
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(
            f"Cannot use prepared bundle {directory}: {error} "
            f"Run prepare-data --base-dir {base.directory} --output-dir <new-directory>."
        ) from error


@contextmanager
def open_bundle(directory: Path, manifest: BundleManifest, stop_event: Event
                ) -> Iterator[tuple[Sequence[Record], list[Record]] | None]:
    """Open disk-backed training rows and eagerly validate the small validation split."""
    with ExitStack() as stack:
        try:
            train = _open_split(stack, directory / "train.parquet", manifest.splits["train"],
                                manifest.tokenizer, stop_event)
            validation = (None if train is None else
                          _read_validation(directory, manifest, stop_event))
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(
                f"Cannot use prepared bundle {directory}: {error} "
                "Run prepare-data with the same --base-dir and --output-dir <new-directory>."
            ) from error
        if train is None or validation is None or stop_event.is_set():
            stack.close()
            yield None
        else:
            yield train, validation


def pack_batch(records: list[Record], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift the targets and their mask together, then right-pad this batch only."""
    inputs = pad_sequence([record.tokens[:-1] for record in records], batch_first=True)
    targets = pad_sequence(
        [record.tokens[1:].masked_fill(~record.mask[1:], IGNORE_TARGET) for record in records],
        batch_first=True, padding_value=IGNORE_TARGET,
    )
    return inputs.to(device), targets.to(device)


class TokenBatcher:
    """Sample training records with replacement using a checkpointable CPU RNG."""

    def __init__(self, records: Sequence[Record], batch_size: int, seed: int,
                 *, direct_answers: Sequence[Record] = ()):
        self.records = records
        self.direct_answers = direct_answers
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        # Choose the source before reading rows; the same saved RNG drives both choices.
        use_qa = ([draw < DIRECT_ANSWER_PERCENT for draw in
                   torch.randint(100, (self.batch_size,), generator=self.generator).tolist()]
                  if self.direct_answers else [False] * self.batch_size)
        qa_count = sum(use_qa)
        tool_indices = iter(torch.randint(len(self.records), (self.batch_size - qa_count,),
                                         generator=self.generator).tolist())
        qa_indices = iter(torch.randint(len(self.direct_answers), (qa_count,),
                                       generator=self.generator).tolist()) if qa_count else iter(())
        return pack_batch([self.direct_answers[next(qa_indices)] if qa else self.records[next(tool_indices)]
                           for qa in use_qa], device)
