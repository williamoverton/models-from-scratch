---
library_name: pytorch
license: cc0-1.0
language:
- en
pipeline_tag: text-generation
datasets:
- HuggingFaceFW/fineweb
- HuggingFaceFW/fineweb-edu
- common-pile/arxiv_papers
- common-pile/youtube
- flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl
- tokyotech-llm/swallow-math
- PrimeIntellect/verifiable-math-problems
tags:
- causal-lm
- base-model
- looped
---

# waltzer-v1.1-54M-base

![Waltzer fairground badge](../waltzer-logo.svg)

I trained **Waltzer v1.1** from scratch to see how much an English language model could do with 54 million parameters. It reads up to **8,192 tokens** and runs the same eight layers twice for every token it writes.

[**Try it in your browser**](https://overton.engineering/projects/waltzer-v1.1#playground) · [**Download the weights and code**](https://huggingface.co/williamoverton/waltzer-v1.1-54M-base/tree/main)

Choose **Complete text** and try **Remember a name**. The model can predict a name from its vocabulary or copy it from an earlier part of the sentence. Change the copy weight in Settings to see what happens when two names compete.

This release is the **base model**. It continues text. The playground runs an 8-bit copy locally, while Chat and Tools use a separate experimental assistant.

[Generate with PyTorch](#generate-with-pytorch) · [Architecture](#how-14-blocks-do-22-steps-of-work) · [Dimensions](#model-dimensions) · [Pretraining](#pretraining) · [Limitations](#evaluation-and-limitations) · [License](#license) · [Training code](https://github.com/williamoverton/models-from-scratch/tree/main/src/waltzer)

## How 14 blocks do 22 steps of work

![Waltzer layer order: three input blocks, two passes through blocks 4 to 11 with a learned blend between passes, then three output blocks.](./architecture.svg)

Read down the left side. The labels name the part of each block that mixes information across tokens. Every block also has a SwiGLU feed-forward layer.

1. **Blocks 1–3** run once. The model saves their output as the initial input to the core.
2. **Blocks 4–11** run twice. After the first pass, a learned gate picks a blend for each token. A value of 0 keeps the saved input, 1 takes the first pass's output, and 0.5 gives them equal weight. LayerNorm prepares that blend for the second pass.
3. **Blocks 12–14** run once. After a final LayerNorm, the vocabulary projection scores each token against its input embedding and adds a learned bias. A 64-channel pointer scores positions up to and including the current input. A learned gate and a no-copy slot determine how much probability stays with the vocabulary projection.

After blocks 5, 7, 9 and 11, each token can reread the pass input and the updates made by completed pairs of core blocks. These depth reads share learned queries across passes, but start a fresh history on each pass.

The two passes share the attention, convolution and feed-forward weights. They have **separate residual gates**. In each block, one gate scales the mixer's RMS-normalized update and another scales the feed-forward update before each is added back. That lets the same block make a large change on one pass and a small correction on the other. Both passes always run.

## Model dimensions

| Setting | Value |
| --- | --- |
| Parameters | 53,744,638 |
| Context | 8,192 tokens |
| Hidden width | 512 |
| Attention | 8 heads of width 64, with learned per-token head gates |
| Convolution | Gated depthwise causal convolution, width 7 |
| Feed-forward | SwiGLU, intermediate width 1,024; gated product clamped to ±2,048 |
| Position encoding | Per-head query and key RMSNorm, then interleaved RoPE (base 10,000) |
| Tokenizer | Byte-level BPE trained on a mixed corpus, with leading spaces attached to words and 32,768 IDs including 12 reserved IDs |
| Vocabulary weights | Shared with input embeddings, plus a separate bias per token |
| Copy head | 64-channel queries and keys, one gate per position, learned no-copy slot |

Local attention sees the last 64 or 128 tokens, including the current token. Global attention sees the entire prefix within the context. In blocks 7 and 11, the second pass queries two histories: the first pass's full prefix and the second pass's latest 128 tokens. Each head learns how to blend the two attention outputs. Neither can see future tokens.

## Generate with PyTorch

Waltzer uses its own PyTorch model and tokenizer. Run `generate.py` rather than `transformers.pipeline`. You'll need Python 3.12 or newer, CUDA PyTorch 2.15 with Triton, and `safetensors`. On a Turing GPU such as the RTX 2080, also install the [pinned FlashAttention fork](https://github.com/williamoverton/flash-attention-2080ti/tree/3b3e89957f702999a8d1759c36be9136066c1d59) using its PyTorch 2.15 build instructions.

Download the full bundle with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). If you're already in the bundle directory, start at `python generate.py`.

```sh
hf download williamoverton/waltzer-v1.1-54M-base --local-dir waltzer-v1.1
cd waltzer-v1.1
python generate.py 'The last train from Nottingham' --max-new-tokens 64 --seed 42
```

Omit the positional prompt to read it from standard input, including any
newlines. For example: `python generate.py --max-new-tokens 128 < prompt.txt`.

`model.safetensors` contains the model weights, not the optimizer or training state. `config.json` describes the architecture and identifies `tokenizer.json` by SHA-256. Generation streams until end-of-document or 8,192 tokens including the prompt. Set `--max-new-tokens` to stop earlier.
Sampling defaults to temperature 0.9, top-k 50 and top-p 0.95. A 1.15 repetition penalty applies once per distinct token in the last 128 generated tokens, excluding whitespace and control tokens. The prompt does not count. Pass `--seed 42` to repeat the same sampling sequence.
The final stderr line reports generated tokens per second, including text streaming but excluding model loading and prompt tokenization.

The generator processes the prompt once. Each pass keeps its own history, and pass two also reads the first pass's global keys and values in place. It streams the first token immediately, then returns up to eight tokens at a time. CUDA Graph replay includes sampling. Single-token residual updates use Triton, installed with Linux CUDA PyTorch. Generation timing includes graph setup.

## Pretraining

The tokenizer learned its merges from 8,000 excerpts spread across all eight training sources in the proportions below. Each excerpt contained 4,096 IDs from the previous 8K tokenizer. Validation text was excluded. A word can merge with one preceding space, while digits stay separate.

Pretraining uses fused AdamW and mixed precision (BF16 on supported GPUs, FP16 on Turing).

The following shares determine how often each source supplies an optimizer update:

| Source | Scheduled share |
| --- | ---: |
| English Wikipedia (February 2026 ZIM snapshot) | 15.0% |
| [Stack Exchange Q&A](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl/tree/88957a0e825f49aeb2a7bfd828cb46b79010b286) | 3.6% |
| [FineWeb `sample-10BT`](https://huggingface.co/datasets/HuggingFaceFW/fineweb/viewer/sample-10BT) | 28.7% |
| [arXiv Papers](https://huggingface.co/datasets/common-pile/arxiv_papers/tree/963fe980c55b353980653f1a27c1dc0c8a2d7058) | 16.5% |
| [YouTube Commons](https://huggingface.co/datasets/common-pile/youtube/tree/1c521ef383cf87402cb9a7b999d3032d8107c972) | 14.6% |
| [PrimeIntellect Verifiable Math Problems](https://huggingface.co/datasets/PrimeIntellect/verifiable-math-problems/tree/2ad7c92aaa5efa5a4a8c74e43d57b432529f339b) | 0.5% |
| [SwallowMath](https://huggingface.co/datasets/tokyotech-llm/swallow-math/tree/014870710de3c5c70e75a61f7c4946185799f958) | 6.1% |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | 15.0% |

FineWeb and FineWeb-Edu can overlap. Nominal counts include repeated exposures. In the original billion-position comparison they also include positions masked after removing Wikipedia references. The wider packs remove those references before tokenization, so every training position has a target.

## Evaluation and limitations

I ran the small experiments on an RTX 2080 and rented RTX 5090s for the main run. The [interactive training curve](https://overton.engineering/projects/waltzer-v1.1#training) shows how the loss changed. Each validation used the same seven held-out windows of 8,192 tokens per source. The overall loss weights each source by its sampling share.

In a [separate experiment](https://github.com/williamoverton/models-from-scratch/blob/main/EXPERIMENTS_LOG.md#23-december--base-and-copy-at-one-billion-positions), I trained two models for a billion positions each. The model with a copy head had **4.7% lower perplexity** on the same 480 held-out windows. That comparison used a shorter context of 1,024 tokens. I didn't repeat it at 8,192.

This is a small, English-focused research model. Treat its output as a continuation of the prompt, not as a verified answer. It can repeat itself, make up facts, or reflect biases in its training data.

## License

The model weights and original source code included in this release are available under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/legalcode). This applies only to rights I hold in those files; it does not change the terms for training data or third-party dependencies.
