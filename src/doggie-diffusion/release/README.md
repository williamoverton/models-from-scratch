---
library_name: pytorch
datasets:
- rmokady/SDIP_dog
tags:
- diffusion
- ddpm
- unconditional-image-generation
---

# Doggie Diffusion

Doggie Diffusion is a pixel-space diffusion model trained from scratch on a single NVIDIA RTX 2080. It generates 64×64 RGB dog images from noise. It takes a random seed, not a text prompt.

[Read the portfolio write-up and try the browser demo](https://overton.engineering/projects/doggie-diffusion) · [View the PyTorch source](https://github.com/williamoverton/models-from-scratch/tree/master/src/doggie-diffusion)

## Samples

These are the 100 generations (seeds 0–99) from the portfolio post, made with the dense-skip model's exponential moving average (EMA) weights at training step **50,014**. The article also uses this [poster image](https://overton.engineering/projects/doggie-diffusion/seed-example.webp) for its denoising video.

![Gallery of 100 generated dog images from seeds 0–99](https://overton.engineering/projects/doggie-diffusion/seeds-0-99.webp)

## Generate with PyTorch

`model.safetensors` contains the EMA weights from that checkpoint at their original precision. It does not include optimizer or training state. The browser demo uses a separate ONNX export from the same checkpoint.

With `uv` and an NVIDIA GPU with CUDA available to PyTorch, run from the source repository root after downloading `model.safetensors`:

```bash
uv run --package doggie-diffusion doggie-diffusion-generate \
  /path/to/model.safetensors --seed 19 --output dog.png
```

This runs the full 1,000-step cosine DDPM sampler and writes one RGB PNG. No dataset or training dashboard is needed. The model uses a timestep-conditioned U-Net with block-level skip connections and spatial self-attention at 16×16 and 8×8 resolution.

## Training data and limitations

The model was trained on 126,841 images from [SDIP Dogs](https://huggingface.co/datasets/rmokady/SDIP_dog), resized to 64×64 RGB. The dataset comes from [Self-Distilled StyleGAN: Towards Generation from Internet Photos](https://arxiv.org/abs/2202.12211) by Mokady et al. No training images are included in this release.

This is a research and educational model. Samples vary in quality; some are blurry or have distorted features. The gallery is a qualitative example, not a benchmark or a measure of breed coverage.
