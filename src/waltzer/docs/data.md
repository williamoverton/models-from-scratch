# Prepare the pretraining corpus

Waltzer v1.1 uses one 32,768-ID byte-pair tokenizer across eight text sources. Wikipedia and Stack Exchange share a pack, so there are seven directories. **If the 32K packs already exist, use them directly.** You don't need to retrain the tokenizer or repack before each run.

[Find the packs](#find-the-packs) · [Train the tokenizer](#train-the-tokenizer) · [Repack](#repack-the-streams) · [Build Wikipedia and QA](#build-wikipedia-and-qa-from-raw-files)

## Find the packs

[PretrainConfig](../src/pretraining/config.py) points to `/mnt/StorageBox/datasets/pretrain-<pack>-32k-ctx1024` by default. Each pack contains `manifest.json`, `tokenizer.json` and binary shards for training and validation. The table shows the [update schedule](../src/pretraining/pretrain_mix.py), **not** the relative size of each corpus. Each update uses one source. Combined validation loss uses the same weights.

| Source | Pack | Updates per 1,000 |
| --- | --- | ---: |
| Wikipedia | `wiki-qa` | 150 |
| [Stack Exchange Q&A](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl/tree/88957a0e825f49aeb2a7bfd828cb46b79010b286) | `wiki-qa` | 36 |
| [FineWeb sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb/viewer/sample-10BT) | `fineweb` | 287 |
| [arXiv Papers](https://huggingface.co/datasets/common-pile/arxiv_papers) | `arxiv` | 165 |
| [YouTube Commons](https://huggingface.co/datasets/common-pile/youtube) | `youtube` | 146 |
| [PrimeIntellect Verifiable Math Problems](https://huggingface.co/datasets/PrimeIntellect/verifiable-math-problems/tree/2ad7c92aaa5efa5a4a8c74e43d57b432529f339b) | `primeintellect-math` | 5 |
| [SwallowMath](https://huggingface.co/datasets/tokyotech-llm/swallow-math/tree/014870710de3c5c70e75a61f7c4946185799f958) | `swallow-math` | 61 |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | `fineweb-edu` | 150 |

FineWeb and FineWeb-Edu were sampled separately without cross-deduplication. The PrimeIntellect snapshot includes its Orca Math examples. Check each source's terms before reuse. SwallowMath carries Llama 3.3 Community License and Common Crawl terms.

At startup, the local trainer checks the manifests, tokenizer hashes, shard paths and sizes. Set `PretrainConfig.verify_shards = True` to scan every shard's SHA-256 and token ID range too. The default cannot detect changes that leave file sizes unchanged. [Remote training](remote-training.md) verifies each file before making it available.

## Train the tokenizer

The following steps reproduce the vocabulary from the project's frozen **8K packs**. They do not download those packs. Each input lives beside its 32K counterpart, with `-8k-` in place of `-32k-`, and shares the same original tokenizer. From the repository root:

```sh
uv run --locked python -m pretraining.train_tokenizer
```

[The trainer](../src/pretraining/train_tokenizer.py) draws 8,000 four-row excerpts (32,768,000 source IDs) across the training splits in the proportions above. Words can absorb one preceding ASCII space. Each digit starts a separate chunk. The 32,768 IDs include 12 control IDs. It writes `trained-models/tokenizers/waltzer-v1.1-32k.json` without overwriting an existing file, then measures compression on held-out text. See the [shared tokenizer guide](../../../libs/model-tokenizer/README.md) for the encoding rules.

## Repack the streams

With `g++` supporting C++20 and the tokenizer in place, run:

```sh
uv run --locked python -m pretraining.repack
```

[Repacking](../src/pretraining/repack.py) converts **all** frozen training and validation streams. It checks the input hashes, removes overlapping boundary IDs and preserves document splits. It publishes each complete pack beside the original, leaving the 8K data untouched. Rerun to skip packs with matching source, tokenizer and cleanup rules. If a previous Wikipedia pack already exists, use `--output-root /path/to/new-packs` and point the launch configuration at the new directories. Never overwrite a pack used by an existing run.

A row has 1,025 IDs. Inputs omit the last ID, targets omit the first, so one row supplies 1,024 next-token positions. A shorter context uses only complete non-overlapping windows: two at 512 or four at 256. A partial tail is discarded. A longer context needs wider packs.

Both preparation routes remove numeric references such as `[72][73]` from **Wikipedia training documents** before tokenization. The next words fill the space. The repacker rejoins old windows first, so it catches references split across rows. The rule matches one to four ASCII digits in brackets and can also remove literal numbers. Validation, Q&A and other sources keep their text.

The trainer reads `sources.wikipedia.train_cleanup` from the manifest. It skips citation scanning for cleaned packs. With the original packs it still filters complete markers per training window and ignores any resulting padding. **A repack changes the corpus fingerprint and row cursor.** Use a new run directory and, for remote training, a new pack ID and run name. Resume existing checkpoints with their original packs.

## Build Wikipedia and QA from raw files

This alternative prepares **only the shared `wiki-qa` pack**. It requires a new output directory and an existing tokenizer. The remaining six packs are still required for pretraining.

```sh
uv run --with libzim==4.1.0 waltzer prepare-pretrain \
  --wikipedia /mnt/StorageBox/project-nomad/storage/zim/wikipedia_en_all_maxi_2026-02.zim \
  --qa /mnt/StorageBox/datasets/stackexchange-title-best-voted-answer \
  --tokenizer trained-models/tokenizers/waltzer-v1.1-32k.json \
  --output-dir /mnt/StorageBox/datasets/pretrain-wiki-qa-32k-ctx1024
```

For local article Parquet (`id`, `title`, `text`), replace the ZIM path and omit `--with libzim==4.1.0`. The Q&A reader accepts JSONL, gzip or a directory of shards. Preparation splits by document before packing and retains up to 1,024 validation windows per source. Use `--workers N` to limit CPU workers or `--windows-per-source N` to cap each source instead of preparing every training window.

[Waltzer guides](README.md)
