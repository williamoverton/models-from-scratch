"""Train matched Waltzer vocabularies from a stratified sample of frozen 8K packs."""

import argparse
from collections.abc import Iterator
from hashlib import sha256
import json
from pathlib import Path
import random

from model_tokenizer import Tokenizer, train_tokenizer
from model_tokenizer.pretokenization import LEADING_SPACE
import numpy as np

from .pretrain_mix import MIX_COUNTS, SOURCES


DATASETS = Path("/mnt/StorageBox/datasets")
TOKENIZER = Path("trained-models/tokenizers/waltzer-v1.1-32k.json")
TOKENIZER_64K = TOKENIZER.with_name("waltzer-v1.1-64k.json")


def original_pack(source: str) -> Path:
    """Locate the frozen source text, with Wikipedia and Q&A sharing a manifest."""
    slug = "wiki-qa" if source in ("wikipedia", "qa") else source.replace("_", "-")
    return DATASETS / f"pretrain-{slug}-8k-ctx1024"


def sample(source: str, split: str, blocks: int, tokenizer: Tokenizer) -> Iterator[str]:
    """Take one random four-row excerpt per equal stratum, in corpus order."""
    root = original_pack(source)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["tokenizer_sha256"] != sha256((original_pack('wikipedia') / 'tokenizer.json').read_bytes()).hexdigest():
        raise ValueError(f"Unexpected source tokenizer for {source}")
    shards = manifest["sources"][source][split]
    ends = np.cumsum([shard["rows"] // 4 for shard in shards])
    rng = random.Random(f"waltzer-42-{source}-{split}")
    pieces = [tokenizer.vocabulary[i] for i in range(len(tokenizer.vocabulary))]
    eod = tokenizer.control_token_ids["<END_OF_DOCUMENT>"]
    current = None
    for i in range(blocks):
        block = rng.randrange(i * int(ends[-1]) // blocks, (i + 1) * int(ends[-1]) // blocks)
        index = int(ends.searchsorted(block, side="right"))
        if index != current:
            shard = shards[index]
            data = np.memmap(root / shard["file"], mode="r", dtype="<u2", shape=(shard["rows"], 1025))
            current = index
        row = 4 * (block - (int(ends[index - 1]) if index else 0))
        # Adjacent rows share their last/first ID. Never learn across document boundaries.
        ids = data[row:row + 4, :-1].reshape(-1)
        start = 0
        for end in [*np.flatnonzero(ids == eod), len(ids)]:
            # An excerpt can start or end in the middle of a UTF-8 code point.
            if end > start:
                yield b"".join(map(pieces.__getitem__, ids[start:end].tolist())).decode("utf-8", errors="ignore")
            start = end + 1


def training_text(tokenizer: Tokenizer) -> Iterator[str]:
    """Use exactly 8,000 excerpts, apportioned by the training schedule."""
    for source in SOURCES:
        blocks = 8 * MIX_COUNTS[source]
        print(f"{source}: {blocks * 4096:,} source IDs", flush=True)
        yield from sample(source, "train", blocks, tokenizer)


def main() -> None:
    """Fit only on training text, then report compression on unseen excerpts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-size", type=int, choices=(32768, 65536), default=32768)
    size = parser.parse_args().vocab_size
    path = TOKENIZER_64K if size == 65536 else TOKENIZER
    if path.exists():
        raise FileExistsError(path)
    old = Tokenizer.load(original_pack("wikipedia") / "tokenizer.json")
    new = train_tokenizer(training_text(old), size, tuple(old.control_token_ids), pretokenization=LEADING_SPACE)
    if new.vocab_size != size:
        raise ValueError("Not enough distinct merges for the target vocabulary.")
    path.parent.mkdir(parents=True, exist_ok=True)
    new.save(path)
    print(f"{path}: {sha256(path.read_bytes()).hexdigest()}", flush=True)
    for source in SOURCES:
        before = after = 0
        for text in sample(source, "validation", 16, old):
            before += len(old.encode(text))
            after += len(new.encode(text))
        print(f"{source} held out: {before:,} → {after:,} ({1-after/before:.1%} fewer)", flush=True)


if __name__ == "__main__":
    main()
