"""Build an assistant research corpus for both finalists from local v3 interactions.

uv run --locked python scripts/waltzer_assistant/prepare.py trained-models/waltzer-rd-20261218/assistant-32k --tokenizer trained-models/tokenizers/waltzer-v1.1-32k.json
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import TemporaryDirectory

from model_tokenizer import Tokenizer
import pyarrow.parquet as pq

from scenarios import examples, rebind_weather
from shared.config import MODELS
from tool_calling.framing import format_record
from tool_calling.prepare_data import ENCODED_SCHEMA, _EncodedSplit, _sha256, _write_json


DATASETS = Path(__file__).resolve().parents[2] / "datasets"
TOOLS = DATASETS / "tool-calling-bundle-v3"
QA = DATASETS / "waltzer-stack-exchange"
SEED = 42
HELD_OUT = ("validation", "confirmation")


def source_rows(bundle: Path, split: str, provenance: dict, count: int | None = None) -> list[dict]:
    """Verify the source file while selecting a fixed, vocabulary-independent sample."""
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest["format"] != "tool-calling-data" or manifest["version"] != 3:
        raise ValueError(f"Expected v3 structured interactions in {bundle}")
    stats = manifest["splits"][split]
    indices = None if count is None else set(Random(SEED).sample(range(stats["records"]), count))
    path = bundle / "structured" / f"{split}.jsonl"
    digest = sha256()
    rows = []
    # Hash during the sequential scan; parse only sampled lines of the 12 GB file.
    with path.open("rb", buffering=1024 * 1024) as source:
        for index, line in enumerate(source):
            digest.update(line)
            if indices is None or index in indices:
                rows.append(json.loads(line))
    if digest.hexdigest() != stats["structured_sha256"]:
        raise ValueError(f"Structured data does not match manifest: {path}")
    provenance.setdefault(bundle.name, {})[split] = digest.hexdigest()
    return rows


def split_tools(rows: list[dict]) -> dict[str, list[dict]]:
    """Separate whole tasks and take one presentation per distinct call sequence."""
    rng = Random(SEED)
    rng.shuffle(rows)
    schemas = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        execution = row["execution"]
        cases = schemas[execution["schema_id"]][execution["task_id"]]
        arguments = tuple(tuple(m["tool_call"]["arguments"]) for m in row["messages"] if "tool_call" in m)
        cases.setdefault(arguments, row)
    if len(schemas) != 12:
        raise ValueError("Expected 12 held-out tool schemas")
    partitions = {split: [] for split in HELD_OUT}
    for tasks in schemas.values():
        # Some tasks have only four distinct inputs. Distribute the richest tasks
        # across both sides, randomizing which side gets first pick per schema.
        ranked = sorted(tasks.values(), key=len, reverse=True)
        order = rng.sample(HELD_OUT, 2)
        for index, split in enumerate(order):
            pool = [row for cases in ranked[index::2] for row in cases.values()]
            partitions[split].extend(rng.sample(pool, 20))
    return partitions


def sample(provenance: dict) -> dict[str, list[dict]]:
    """Partition held-out tasks before adding independent weather and chat cases."""
    splits = split_tools(source_rows(TOOLS, "validation", provenance))
    held_out_schemas = {row["execution"]["schema_id"] for rows in splits.values() for row in rows}
    qa = source_rows(QA, "validation", provenance)
    rng = Random(SEED)
    rng.shuffle(qa)
    for offered in (False, True):
        group = [row for row in qa if bool(row["tools"]) == offered]
        if len(group) != 64:
            raise ValueError("Expected 64 held-out QA pairs per tool condition")
        for index, split in enumerate(HELD_OUT):
            splits[split].extend(group[index::2])

    train = source_rows(TOOLS, "train", provenance, 30_000)
    if any(row["execution"]["schema_id"] in held_out_schemas for row in train):
        raise ValueError("Overlapping train and held-out tool schemas")
    direct = source_rows(QA, "train", provenance, 3_000)
    questions = {row["messages"][0]["content"] for row in qa}
    if len(questions) != len(qa) or any(row["messages"][0]["content"] in questions for row in direct):
        raise ValueError("Repeated held-out QA question")
    train.extend(direct)
    splits["train"] = train
    for split, rows in splits.items():
        rows.extend(examples(split))
    Random(SEED).shuffle(train)
    return splits


def write_split(directory: Path, split: str, rows: list[dict], tokenizer: Tokenizer) -> dict:
    """Keep inspectable histories aligned with the assistant-only encoded targets."""
    limit = min(config.context_length for config in MODELS.values())
    structured = directory / "structured" / f"{split}.jsonl"
    parquet = directory / f"{split}.parquet"
    with structured.open("x", encoding="utf-8") as output, pq.ParquetWriter(parquet, ENCODED_SCHEMA) as writer:
        encoded = _EncodedSplit(writer)
        for number, row in enumerate(rows, 1):
            formatted = format_record(tokenizer, row)
            shifted = len(formatted["tokens"]) - 1
            if shifted > limit:
                raise ValueError(f"{split}:{number}: {shifted} inputs exceed {limit}; refusing to truncate or resample")
            formatted["schema_id"] = row["execution"]["schema_id"]
            encoded.append(formatted)
            output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        encoded.flush()
    return {
        "records": encoded.records,
        "max_tokens": encoded.max_tokens,
        "total_tokens": encoded.total_tokens,
        "sha256": _sha256(parquet),
        "structured_sha256": _sha256(structured),
    }


def prepare(output: Path, tokenizer_path: Path, variant: str) -> dict:
    """Publish a complete comparison dataset only when every interaction fits."""
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary)
        (directory / "structured").mkdir()
        path = directory / "tokenizer.json"
        copyfile(tokenizer_path, path)
        tokenizer = Tokenizer.load(path)
        provenance = {}
        rows = sample(provenance)
        if variant == "spaced":
            # One wire-format space per argument, including empty and whitespace values.
            # Do not strip the original payload or change how a user prompt is tokenized.
            for split in rows.values():
                for row in split:
                    for message in row["messages"]:
                        if "tool_call" in message:
                            call = message["tool_call"]
                            message["tool_call"] = {**call, "arguments": [" " + value for value in call["arguments"]]}
        elif variant == "rebind":
            rebind_weather(rows["train"])
        manifest = {
            "seed": SEED,
            "source_structured_sha256": provenance,
            "tokenizer_sha256": _sha256(path),
            "splits": {split: write_split(directory, split, records, tokenizer) for split, records in rows.items()},
        }
        if variant != "standard":
            manifest["intervention"] = variant
        _write_json(directory / "manifest.json", manifest)
        directory.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--variant", choices=("standard", "spaced", "rebind"), default="standard")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.tokenizer, args.variant), indent=2))
