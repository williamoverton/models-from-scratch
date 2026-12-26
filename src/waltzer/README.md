# Waltzer v1.1

![Waltzer fairground badge](waltzer-logo.svg)

**`waltzer-v1.1-54M-base`** is a small English language model trained from scratch in PyTorch. It runs the same eight blocks twice and learns when to copy a token from the text it has already read.

[Try it](#try-it) · [Model details](#model-details) · [Results](#results) · [Limitations](#limitations) · [Guides](docs/README.md)

## Try it

Give Waltzer the beginning of a passage. With a [local v1.1 bundle](docs/getting-started.md#continue-a-prompt) and CUDA, run this from the workspace root:

```sh
uv run --locked python trained-models/releases/waltzer-v1.1-54M-base/generate.py \
  'The parcel was addressed to Rowan. The name on the parcel was' --max-new-tokens 32
```

The weights aren't in Git. You can [build a bundle from a checkpoint](docs/release.md) or [train from scratch](docs/pretraining.md). The earlier [public v1 model](https://huggingface.co/williamoverton/waltzer-v1-40M-base) uses its own bundled code.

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

The [one-billion-position comparison](../../EXPERIMENTS_LOG.md#23-december--base-and-copy-at-one-billion-positions) used **1,024-token windows**. Waltzer achieved **2.93185 validation loss** versus **2.97984** without the copy head. That is 4.7% lower perplexity. Loss was lower on all eight sources.

Both runs used the same 480 held-out windows. The last validation was at update 240,000. The final save at 244,100 covered 997,615,225 scored targets per run. The [8K training benchmarks](docs/remote-training.md#choose-a-context) measure speed and memory, not how reliably Waltzer uses distant text.

## Limitations

Waltzer can repeat itself, lose the topic or reuse the wrong detail. In [shorter experiments](../../EXPERIMENTS_LOG.md#two-candidates-for-the-larger-gpu), copying helped it recover story endings but hurt when it had to choose between two science passages. Lower loss alone doesn't establish better reasoning.

This is a base model, not a chat assistant. Use it for text completion, [controlled evaluation](docs/evaluation.md) and [fine-tuning experiments](docs/tool-calling.md). The tool examples use simulated results. They never execute generated calls.

The [assistant recipe](docs/assistant-recipe.md) reuses the reasoning and tool-use lessons on a new compatible base. With a local post-trained checkpoint you can [chat in the terminal](docs/assistant-experiments.md#chat-in-the-terminal) or [compare direct replies with a short planning step](docs/assistant-experiments.md#compare-direct-answers-and-planning). The 32K base does not contain the extra planning tokens.

[All Waltzer guides](docs/README.md) · [Experiment log](../../EXPERIMENTS_LOG.md) · [Release card and license](release/README.md#license)
