# Prepare the pretraining corpus

Waltzer v1.1 uses one 32,768-ID byte-pair tokenizer across eight text sources. Wikipedia and Stack Exchange share a pack, so there are seven directories. The vocabulary size and the **32,768 next-token positions per stored row** are separate choices. The same files work for shorter models.

[Find the packs](#find-the-packs) · [Train the tokenizer](#train-the-tokenizer) · [Repack](#repack-the-streams) · [Build Wikipedia and QA](#build-wikipedia-and-qa-from-raw-files)

## Find the packs

[PretrainConfig](../src/pretraining/config.py) points to `/mnt/StorageBox/datasets/pretrain-<pack>-32k-ctx32768`. Each pack contains `manifest.json`, `tokenizer.json` and binary shards for training and validation. If you have these directories, you can [start training](pretraining.md) without preparing data again.

The table shows the [update schedule](../src/pretraining/pretrain_mix.py), **not** the relative size of each corpus. Each update uses one source. Combined validation loss uses the same weights.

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

To reproduce the vocabulary, start with the project's frozen `pretrain-<pack>-8k-ctx1024` directories. They share the same original tokenizer. The following command does not download them. From the repository root:

```sh
uv run --locked python -m pretraining.train_tokenizer
```

[The trainer](../src/pretraining/train_tokenizer.py) draws 8,000 four-row excerpts (32,768,000 source IDs) across the training splits in the proportions above. Words can absorb one preceding ASCII space. Each digit starts a separate chunk. The 32,768 IDs include 12 control IDs. It writes `trained-models/tokenizers/waltzer-v1.1-32k.json` without overwriting an existing file, then measures compression on held-out text. See the [shared tokenizer guide](../../../libs/model-tokenizer/README.md) for the encoding rules.

## Repack the streams

To widen the existing `pretrain-<pack>-32k-ctx1024` packs, use the same tokenizer, Python 3.14 and a C++20 `g++`. Allow about 115 GB of free space alongside the originals.

```sh
uv run --locked python -m pretraining.repack --from-32k
```

[Repacking](../src/pretraining/repack.py) checks the input hashes and row overlaps. It joins each split in order, keeping the shared boundary token once. Unchanged streams retain their token IDs. Only Wikipedia training text needs re-encoding. Omitting `--from-32k` instead converts everything from the frozen 8K vocabulary. The two routes can have different tails and pack IDs.

The command publishes each complete directory beside its input and skips matching outputs on restart. For a different build, use `--output-root /path/to/new-packs` and update the paths in `PretrainConfig`. Never replace a pack used by a run.

Each row holds 32,769 little-endian `uint16` IDs. Inputs omit the last ID and targets omit the first. A full shard holds 256 rows (about 16 MiB). At packing time only the incomplete tail of each source and split is dropped. At training time the loader exposes complete model windows within each stored row:

| Model context | Windows per row | Unused targets per row |
| ---: | ---: | ---: |
| 1,024 | 32 | 0 |
| 4,096 | 8 | 0 |
| 8,192 (v1.1) | 4 | 0 |
| 16,384 | 2 | 0 |
| 24,576 | 1 | 8,192 |
| 32,768 | 1 | 0 |

At 16,384, one window predicts IDs 1–16,384 and the next predicts 16,385–32,768. ID 16,384 becomes the second window's first input. No target repeats and attention starts afresh in each window. Training and validation use the same split rule.

Both preparation routes remove numeric references such as `[72][73]` from **Wikipedia training documents** before tokenization. The next words fill the space. The repacker rejoins old windows first, so it catches references split across rows. The rule matches one to four ASCII digits in brackets and can also remove literal numbers. Validation, Q&A and other sources keep their text.

The trainer requires `sources.wikipedia.train_cleanup` to be `numeric-brackets-v1`. It rejects unmarked packs rather than editing or padding a batch. **A new pack needs a new run.** The manifest fingerprint and row cursor change. To keep compatible weights without resuming the old optimizer, see [initialize from weights](pretraining.md#resume-or-start-from-weights). For R2, see [publish a pack](remote-training.md#publish-a-pack).

## Build Wikipedia and QA from raw files

This alternative prepares **only the shared `wiki-qa` pack**. It requires a new output directory and an existing tokenizer. The remaining six packs are still required for pretraining.

```sh
uv run --with libzim==4.1.0 waltzer prepare-pretrain \
  --wikipedia /mnt/StorageBox/project-nomad/storage/zim/wikipedia_en_all_maxi_2026-02.zim \
  --qa /mnt/StorageBox/datasets/stackexchange-title-best-voted-answer \
  --tokenizer trained-models/tokenizers/waltzer-v1.1-32k.json \
  --output-dir /mnt/StorageBox/datasets/pretrain-wiki-qa-32k-ctx32768
```

For local article Parquet (`id`, `title`, `text`), replace the ZIM path and omit `--with libzim==4.1.0`. The Q&A reader accepts JSONL, gzip or a directory of shards. Preparation splits by document before packing and retains up to 1,024 validation windows per source. Use `--workers N` to limit CPU workers or `--windows-per-source N` to cap each source instead of preparing every training window.

[Waltzer guides](README.md)
