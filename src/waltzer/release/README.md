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

# waltzer-v1.1-46M-base

![Waltzer fairground badge](../waltzer-logo.svg)

Waltzer v1.1 is a small English language model I trained from scratch on a single RTX 2080. Give it the start of a passage and it will try to continue it. It's a base model, with no instruction tuning or tool training.

The original [waltzer-v1-40M-base](https://huggingface.co/williamoverton/waltzer-v1-40M-base) could start a convincing paragraph and lose the thread a few sentences in. I wanted to see whether giving the model more control over what it changes on its second pass would help. I kept the same eight-block core and added one block on either side.

[Original project and browser demo (40M)](https://overton.engineering/projects/waltzer) · [Training code](https://github.com/williamoverton/models-from-scratch/tree/main/src/waltzer)

## How 14 blocks do 22 steps of work

![Waltzer layer order: three input blocks, two passes through blocks 4 to 11 with a learned blend between passes, then three output blocks.](./architecture.svg)

Read down the left side. The labels name the part of each block that mixes information across tokens. Every block also has a SwiGLU feed-forward layer.

1. **Blocks 1–3** run once. The model saves their output as the initial input to the core.
2. **Blocks 4–11** run twice. After the first pass, a learned gate picks a blend for each token. A value of 0 keeps the saved input, 1 takes the first pass's output, and 0.5 gives them equal weight. LayerNorm prepares that blend for the second pass.
3. **Blocks 12–14** run once. A final LayerNorm and a linear projection produce a score for each of the 8,192 possible next tokens.

The two passes share the attention, convolution and feed-forward weights. They have **separate residual gates**. In each block, one gate scales the mixer's RMS-normalized update and another scales the feed-forward update before each is added back. That lets the same block make a large change on one pass and a small correction on the other. Both passes always run.

## Model dimensions

| Setting | Value |
| --- | --- |
| Parameters | 45,671,981 |
| Context | 800 tokens |
| Hidden width | 512 |
| Attention | 8 heads of width 64, with learned per-token head gates |
| Convolution | Gated depthwise causal convolution, width 7 |
| Feed-forward | SwiGLU, intermediate width 1,024; gated product clamped to ±2,048 |
| Position embeddings | Learned absolute positions |
| Tokenizer | Byte-level BPE with 8,192 IDs, including 12 reserved IDs; end-of-document is 8191 |
| Output weights | Untied from input embeddings |

Local attention sees the last 64 or 128 tokens, including the current token. Global attention sees the entire prefix within the 800-token context.

## Generate with PyTorch

Keep the bundled tokenizer, model source and weights together. The example uses CUDA and PyTorch, not Transformers. On a Turing GPU, install the [pinned FlashAttention fork](https://github.com/williamoverton/flash-attention-2080ti/tree/3b3e89957f702999a8d1759c36be9136066c1d59) using its PyTorch 2.15 build instructions. Install `safetensors` in the same environment, then run from the bundle directory:

```sh
python generate.py 'Nottinghamshire is located in the center of'
```

Omit the positional prompt to read it from standard input, including any
newlines. For example: `python generate.py --max-new-tokens 128 < prompt.txt`.

`model.safetensors` contains the model weights, not the optimizer or training state. `config.json` describes the architecture and identifies `tokenizer.json` by SHA-256. Generation streams until end-of-document or 800 tokens including the prompt. Set `--max-new-tokens` to stop earlier.
Sampling defaults to temperature 0.9, top-k 50 and top-p 0.95. A 1.15 repetition penalty applies once per distinct token in the last 128 generated tokens, excluding whitespace and control tokens. The prompt does not count. Pass `--seed 42` to repeat the same sampling sequence.
The final stderr line reports generated tokens per second, including text streaming but excluding model loading and prompt tokenization.

The generator processes the prompt once and caches attention and convolution history separately for each pass. It streams the first token immediately, then returns up to eight tokens at a time. CUDA Graph replay includes sampling. Single-token residual updates use Triton, installed with Linux CUDA PyTorch. Generation timing includes graph setup.

## Pretraining

Pretraining uses fused AdamW, FP16 mixed precision, and four 800-token sequences per update. The learning rate warms up over 4 million nominal target tokens to `3e-4`, then decays to `3e-5` at 200 million and stays there.

The following shares determine how often each source supplies an optimizer update:

| Source | Final share |
| --- | ---: |
| English Wikipedia (February 2026 ZIM snapshot) | 15.0% |
| [Stack Exchange Q&A](https://huggingface.co/datasets/flax-sentence-embeddings/stackexchange_title_best_voted_answer_jsonl/tree/88957a0e825f49aeb2a7bfd828cb46b79010b286) | 3.6% |
| [FineWeb `sample-10BT`](https://huggingface.co/datasets/HuggingFaceFW/fineweb/viewer/sample-10BT) | 28.7% |
| [arXiv Papers](https://huggingface.co/datasets/common-pile/arxiv_papers/tree/963fe980c55b353980653f1a27c1dc0c8a2d7058) | 16.5% |
| [YouTube Commons](https://huggingface.co/datasets/common-pile/youtube/tree/1c521ef383cf87402cb9a7b999d3032d8107c972) | 14.6% |
| [PrimeIntellect Verifiable Math Problems](https://huggingface.co/datasets/PrimeIntellect/verifiable-math-problems/tree/2ad7c92aaa5efa5a4a8c74e43d57b432529f339b) | 0.5% |
| [SwallowMath](https://huggingface.co/datasets/tokyotech-llm/swallow-math/tree/014870710de3c5c70e75a61f7c4946185799f958) | 6.1% |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) | 15.0% |

FineWeb and FineWeb-Edu were not deduplicated against each other. The training token counter counts 3,200 targets per completed update; it does not measure unique tokens or subtract targets masked by Wikipedia citation filtering.

## Evaluation and limitations

Internal next-token validation uses 60 fixed held-out windows per source and weights each source by its sampling share. It does not measure how long generated text stays coherent. Both the depth and the gates changed from the 40M model, so a comparison between the two can't isolate the effect of gating.

This is a small, English-focused research model. Treat its output as a continuation of the prompt, not as a verified answer. It can repeat itself, make up facts, or reflect biases in its training data.

## License

The model weights and original source code included in this release are available under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/legalcode). This applies only to rights I hold in those files; it does not change the terms for training data or third-party dependencies.
