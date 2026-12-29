# Models from scratch

I build and train small AI models from scratch to investigate how they learn
under a tight compute budget. The featured projects use PyTorch and can train
on a single NVIDIA GPU.

How far can a small model go? I use controlled examples where the expected
behavior is clear, then look at harder problems like image generation and tool
calling, where loss alone can't tell me whether the model is doing what I want.
The code, notebooks, and design notes are meant to be read and experimented with.

## Model projects

| Project | What it explores |
| --- | --- |
| [Doggie Diffusion](src/doggie-diffusion/README.md) | Pixel-space diffusion for 64×64 dog images, with fixed-seed comparisons of denoising steps and EMA weights. |
| [Waltzer v1.1](src/waltzer/README.md) | A 54M-parameter language model that loops through the same core twice and learns when to copy from its context. [Training, evaluation and tool-calling guides](src/waltzer/docs/README.md). |

## Running the experiments

Start with the [development guide](DEVELOMENT.md) for Python, uv, and CUDA
setup. For a first run, follow the [Doggie Diffusion dataset preparation guide](src/doggie-diffusion/README.md#prepare-the-dataset),
then launch the training dashboard from the repository root:

```sh
uv run doggie-diffusion
```

## Shared tools and notes

- [Training dashboard](libs/model-training/README.md): training controls, live and saved metrics, and previews of generated images or text.
- [Tokenizer](libs/model-tokenizer/README.md): train a vocabulary and inspect how text maps to token IDs.
- [Console experiments](scripts/): smaller scripts for isolating pieces of a training run.
- [Waltzer experiment log](EXPERIMENTS_LOG.md): architecture trials, matched evaluations, and single- and multi-GPU training results. [Proposed v1.2 experiments](src/waltzer/docs/v1.2-plan.md).
- [Design log](design-log/): decisions and tradeoffs behind the models and training runs.
