"""Read raw Stack Exchange pairs and share the pretraining holdout rule."""

from collections.abc import Iterator
from contextlib import ExitStack, closing
import gzip
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path

QA_SOURCE = "qa"
VALIDATION_MODULUS = 100
_QA_OPEN_SHARDS = 32
_QA_RECORDS_PER_TURN = 8


def held_out_document(source_prefix: bytes, document_id: str) -> bool:
    """Split on the first eight SHA-256 bytes of the source, NUL, and ID."""
    bucket = int.from_bytes(sha256(source_prefix + document_id.encode("utf-8")).digest()[:8], "big")
    return bucket % VALIDATION_MODULUS == 0


def qa_input_files(path: Path) -> list[Path]:
    if path.is_dir():
        files = sorted(file for file in path.glob("*.jsonl.gz") if file.is_file())
        if not files:
            raise ValueError(f"No .jsonl.gz input files found in {path}.")
        return files
    if path.is_file() and path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        return [path]
    raise ValueError(f"Q&A input must be a JSONL file or directory of .jsonl.gz files: {path}")


def _qa_file_pairs(path: Path) -> Iterator[tuple[str, str, str]]:
    open_text = gzip.open if path.suffix.lower() == ".gz" else open
    with open_text(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc.msg}") from exc
            if isinstance(record, dict):
                question, answer = record.get("title_body"), record.get("upvoted_answer")
            elif isinstance(record, list) and len(record) == 2:
                question, answer = record
            else:
                raise ValueError(f"{path}:{line_number}: expected a Q&A object or pair.")
            if not isinstance(question, str) or not isinstance(answer, str):
                raise ValueError(f"{path}:{line_number}: expected two Q&A strings.")
            question, answer = question.strip(), answer.strip()
            if question and answer:
                # Raw shards have no ID. Group the same question even if
                # duplicated across files with different top answers.
                yield " ".join(question.split()).casefold(), question, answer


def qa_pairs(files: list[Path]) -> Iterator[tuple[str, str, str]]:
    """Yield the normalized question ID and original pair with bounded open shards."""
    # Spread each group across sorted filenames and interleave short runs so a
    # capped corpus spans many communities without unbounded open descriptors.
    groups = (len(files) + _QA_OPEN_SHARDS - 1) // _QA_OPEN_SHARDS
    for group in range(groups):
        with ExitStack() as stack:
            active = [
                stack.enter_context(closing(_qa_file_pairs(path)))
                for path in files[group::groups]
            ]
            while active:
                remaining = []
                for pairs in active:
                    count = 0
                    for count, pair in enumerate(islice(pairs, _QA_RECORDS_PER_TURN), 1):
                        yield pair
                    if count == _QA_RECORDS_PER_TURN:
                        remaining.append(pairs)
                active = remaining
