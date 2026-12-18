"""Prepare a complete offline tool-calling data bundle in a new directory."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from model_tokenizer import Tokenizer
from model_tokenizer.pretokenization import split_chunks
import pyarrow as pa
import pyarrow.parquet as pq

from shared.corpus import qa_input_files
from shared.corpus_encoding import chunk_encoder

from .data_generation import DEFAULT_SEED, SPLITS, STACK_EXCHANGE_SOURCE, write_qa_examples, write_structured_splits
from .framing import CONTROL_TOKENS, format_record
from .tool_base import DEFAULT_BASE_DIR, ToolBase

MANIFEST_FORMAT = "tool-calling-data"
MANIFEST_VERSION = 3
ENCODED_SCHEMA = pa.schema([
    pa.field("tokens", pa.list_(pa.field("element", pa.int32(), nullable=False)), nullable=False),
    pa.field("loss_mask", pa.list_(pa.field("element", pa.bool_(), nullable=False)), nullable=False),
    pa.field("schema_id", pa.string(), nullable=False),
])
_ROW_GROUP_SIZE = 2048


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")


@dataclass
class _EncodedSplit:
    destination: pq.ParquetWriter
    records: int = 0
    total_tokens: int = 0
    min_tokens: int | None = None
    max_tokens: int = 0
    rows: list[dict] = field(default_factory=list)

    def append(self, formatted: dict) -> None:
        length = len(formatted["tokens"])
        self.records += 1
        self.total_tokens += length
        self.min_tokens = length if self.min_tokens is None else min(self.min_tokens, length)
        self.max_tokens = max(self.max_tokens, length)
        self.rows.append(formatted)
        if len(self.rows) == _ROW_GROUP_SIZE:
            self.flush()

    def flush(self) -> None:
        if self.rows:
            self.destination.write_table(pa.Table.from_pylist(self.rows, schema=ENCODED_SCHEMA))
            self.rows.clear()


def _encode_splits(
    directory: Path, tokenizer: Tokenizer, *, qa_files: list[Path] | None, seed: int, context_length: int,
) -> dict:
    """Write typed Parquet in bounded batches; retain only fitting raw QA pairs."""
    encode_chunk = chunk_encoder(tokenizer)

    def encode_text(text: str) -> list[int]:
        return [token for chunk in split_chunks(text) for token in encode_chunk(chunk)]

    def encode_record(record: dict) -> dict:
        formatted = format_record(tokenizer, record, encode_text=encode_text)
        schema_id = record["execution"]["schema_id"]
        if not isinstance(schema_id, str) or not schema_id:
            raise ValueError("expected a nonempty schema ID")
        formatted["schema_id"] = schema_id
        return formatted

    structured = directory / "structured"
    structured_paths = {split: structured / f"{split}.jsonl" for split in SPLITS}
    encoded_paths = {split: directory / f"{split}.parquet" for split in SPLITS}
    overlength = {}
    with ExitStack() as stack:
        writers = {
            split: _EncodedSplit(stack.enter_context(pq.ParquetWriter(path, ENCODED_SCHEMA)))
            for split, path in encoded_paths.items()
        }
        if qa_files is None:
            for split, path in structured_paths.items():
                for line_number, record in enumerate(_records(path), 1):
                    try:
                        formatted = encode_record(record)
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"structured/{path.name}:{line_number}: {exc}") from exc
                    writers[split].append(formatted)
                if not writers[split].records:
                    raise ValueError(f"No records were generated for {split}.")
        else:
            structured.mkdir()
            outputs = {
                split: stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))
                for split, path in structured_paths.items()
            }

            def emit(split: str, record: dict) -> bool:
                formatted = encode_record(record)
                if len(formatted["tokens"]) > context_length:
                    return False
                outputs[split].write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                writers[split].append(formatted)
                return True

            overlength = write_qa_examples(qa_files, emit, seed=seed)
        for writer in writers.values():
            writer.flush()

    return {
        split: {
            "sha256": _sha256(encoded_paths[split]),
            "structured_sha256": _sha256(structured_paths[split]),
            "records": writer.records,
            "total_tokens": writer.total_tokens,
            "min_tokens": writer.min_tokens,
            "max_tokens": writer.max_tokens,
            **({"overlength": overlength[split]} if qa_files is not None else {}),
        }
        for split, writer in writers.items()
    }


def prepare_data(
    output_dir: str | Path, *, base_dir: Path = DEFAULT_BASE_DIR,
    context_length: int | None = None, seed: int = DEFAULT_SEED,
    qa: Path | None = None,
) -> dict:
    """Publish either simulated tool interactions or a standalone direct-answer supplement."""
    base = ToolBase.load(base_dir)
    # The final token is a target, not a model input.
    max_row_length = base.config.context_length + 1
    if context_length is None:
        context_length = max_row_length
    if type(context_length) is not int or context_length <= 0:
        raise ValueError("context_length must be a positive integer.")
    if context_length > max_row_length:
        raise ValueError(f"--context-length must not exceed {max_row_length} tokens for {base_dir}.")
    if type(seed) is not int:
        raise ValueError("seed must be an integer.")
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    qa_files = None if qa is None else qa_input_files(qa)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".tool-calling-prepare-") as temporary:
        staging = Path(temporary)
        tokenizer_bytes = base.read_tokenizer()
        tokenizer_path = staging / "tokenizer.json"
        tokenizer_path.write_bytes(tokenizer_bytes)
        tokenizer = Tokenizer.load(tokenizer_path)
        if (tokenizer.vocab_size != base.vocab_size
                or tokenizer.control_token_ids.get("<END_OF_DOCUMENT>") != base.eod_token_id
                or set(tokenizer.control_token_ids) != set(CONTROL_TOKENS)):
            raise ValueError(f"Tokenizer in {base_dir} does not match the Waltzer tool protocol.")
        if qa_files is None:
            write_structured_splits(staging / "structured", seed=seed)
        splits = _encode_splits(staging, tokenizer, qa_files=qa_files, seed=seed, context_length=context_length)
        measured_max = max(stats["max_tokens"] for stats in splits.values())
        if measured_max > context_length:
            guidance = (f"Retry with --context-length {measured_max}."
                        if measured_max <= max_row_length
                        else f"The complete interactions do not fit this Base's {max_row_length}-token row limit.")
            raise ValueError(f"Maximum encoded row is {measured_max} tokens, exceeding context length "
                             f"{context_length}. No bundle was published. {guidance}")

        manifest = {
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "seed": seed,
            "context_length": context_length,
            "tokenizer_sha256": base.tokenizer_sha256,
            "control_token_ids": dict(tokenizer.control_token_ids),
            "splits": splits,
        }
        if qa_files is not None:
            manifest["source"] = STACK_EXCHANGE_SOURCE
        manifest_path = staging / "manifest.json"
        _write_json(manifest_path, manifest)

        # Claim the destination exclusively and put the manifest in place last.
        # If moving any earlier artifact fails, there is no usable manifest.
        output_dir.mkdir(exist_ok=False)
        for artifact in staging.iterdir():
            if artifact != manifest_path:
                artifact.rename(output_dir / artifact.name)
        manifest_path.rename(output_dir / manifest_path.name)
    return manifest
