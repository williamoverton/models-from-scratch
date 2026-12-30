# Waltzer v1.1

![Waltzer fairground badge](waltzer-logo.svg)

**`waltzer-v1.1-54M-base`** is a small English language model trained from scratch in PyTorch. It runs the same eight blocks twice and learns when to copy a token from the text it has already read.

[Try it](#try-it) · [Model details](#model-details) · [Results](#results) · [Limitations](#limitations) · [Guides](docs/README.md)

## Try it

[Try Waltzer in your browser](https://overton.engineering/projects/waltzer-v1.1#playground) or [download the base model from Hugging Face](https://huggingface.co/williamoverton/waltzer-v1.1-54M-base). Choose **Complete text** for the base model. Chat and Tools use a separate experimental assistant.

With the [selected v1.1 bundle](docs/getting-started.md#continue-a-prompt) and CUDA, run this from the workspace root:

```sh
uv run --locked python trained-models/releases/waltzer-v1.1-54M-base-1215000/generate.py \
  'The parcel was addressed to Rowan. The name on the parcel was' --max-new-tokens 32
```

You can also [build a bundle from a checkpoint](docs/release.md) or [train from scratch](docs/pretraining.md). The earlier [public v1 model](https://huggingface.co/williamoverton/waltzer-v1-40M-base) uses its own bundled code.

## Model details

| Property | Waltzer v1.1 |
| --- | --- |
| Task | Causal text completion, before instruction or tool fine-tuning |
| Parameters | 53,744,638 |
| Context | 8,192 tokens, shared by the prompt and continuation |
| Vocabulary | 32,768 byte-pair tokens, including 12 control IDs |
| Architecture | 3 input blocks, an 8-block core run twice, 3 output blocks |
| Prediction | Tied vocabulary projection and a 64-channel causal copy head |

The model combines short convolutions with local and global attention. Inside the loop, each token can revisit earlier layers' updates. At the output, a name that occurs several times can receive probability from every occurrence as well as from the vocabulary. [Follow one prediction through the model.](docs/architecture.md)

The [eight training sources](docs/data.md#find-the-packs) include web pages, Wikipedia, questions and answers, scientific papers, transcripts and maths problems.

## Results

The [8K run](../../EXPERIMENTS_LOG.md#25-december--continuing-the-8k-run-to-10b-tokens) finished at **10,000,793,600 training tokens**. For text completion we kept the checkpoint with the lowest weighted validation loss: **2.624223** at update **1,215,000** (9,953,280,000 tokens). All eight sources improved between the 5B and 10B stages. Each validation used seven fixed 8K windows per source.

Why keep the copy head? In a [separate comparison at 1,024 tokens](../../EXPERIMENTS_LOG.md#23-december--base-and-copy-at-one-billion-positions), validation loss was 2.93185 with copying and 2.97984 without it. That's 4.7% lower perplexity on the same 480 held-out windows. We trained the [8K model](../../EXPERIMENTS_LOG.md#23-december--the-main-8k-run) from scratch with the copy head.

## Limitations

Waltzer can repeat itself, lose the topic or reuse the wrong detail. In [shorter experiments](../../EXPERIMENTS_LOG.md#two-candidates-for-the-larger-gpu), copying helped it recover story endings but hurt when it had to choose between two science passages. Lower loss alone doesn't establish better reasoning.

This is a base model, not a chat assistant. Use it for text completion, [controlled evaluation](docs/evaluation.md) and [fine-tuning experiments](docs/tool-calling.md). The tool examples use simulated results. They never execute generated calls.

The separate [research assistant](docs/assistant-experiments.md#chat-in-the-terminal) answered 27 of 48 reading questions but gave useful replies on both turns of only 1 of 88 sampled exchanges in our [final comparison](../../EXPERIMENTS_LOG.md#1617-utc--final-confirmation-and-recommendation). These counts include two draws per case. The [assistant recipe](docs/assistant-recipe.md) reuses earlier lessons on a compatible base. The base weights don't include the assistant's extra planning tokens.

[All Waltzer guides](docs/README.md) · [Experiment log](../../EXPERIMENTS_LOG.md) · [Release card and license](release/README.md#license)
