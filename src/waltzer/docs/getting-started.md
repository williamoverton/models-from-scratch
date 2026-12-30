# Getting started with Waltzer

To try the base model without installing anything, select **Complete text** in the [browser playground](https://overton.engineering/projects/waltzer-v1.1#playground). It runs a quantized copy on your device. For the FP32 release, follow the [standalone instructions on Hugging Face](https://huggingface.co/williamoverton/waltzer-v1.1-54M-base#generate-with-pytorch).

To work in this repository, run the commands below from the workspace root.

## Install the Turing attention extension

Follow the [workspace setup](../../../DEVELOMENT.md) for Python, uv and CUDA. On Linux x86-64 with Python 3.14, the workspace depends on a local FlashAttention wheel. Put it in `.wheels/` **before the first sync**, even on a newer GPU. The wheel is not in Git.

If the wheel is in your Downloads directory:

```sh
wheel=flash_attn-2.7.3-cp314-cp314-linux_x86_64.whl
install -Dm644 "$HOME/Downloads/$wheel" ".wheels/$wheel"
uv sync --locked
```

If you don't have the wheel, build it from the [pinned Turing fork](https://github.com/williamoverton/flash-attention-2080ti/tree/3b3e89957f702999a8d1759c36be9136066c1d59) for CPython 3.14, PyTorch 2.15 and CUDA 13.2. The RTX 2080 uses its FP16 windowed attention kernels. Training on Ampere and newer GPUs uses PyTorch's native windowed attention with BF16. Neither path falls back to CPU.

## Continue a prompt

Download the [selected v1.1 checkpoint](release.md#select-a-checkpoint) into a new directory with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli). If you already have the bundle, skip the download. Keep `generate.py`, the weights, tokenizer, config and bundled Python packages together.

```sh
hf download williamoverton/waltzer-v1.1-54M-base \
  --local-dir trained-models/releases/waltzer-v1.1-54M-base-1215000
```

If you [build a different bundle](release.md#build-a-standalone-bundle), substitute its directory below.

```sh
uv run --locked python trained-models/releases/waltzer-v1.1-54M-base-1215000/generate.py \
  'The last train from Nottingham' --max-new-tokens 64 --seed 42
```

The runner prints the prompt and streams a continuation. Omit the prompt to read from stdin. By default it stops at the document boundary or when the prompt and continuation together reach 8,192 tokens. The prompt must leave room for at least one new token.

Try a prefix such as `The parcel was addressed to Rowan. The name on the parcel was` to see whether the model reuses the name. A correct continuation on one prompt doesn't measure recall. See [evaluation](evaluation.md) for controlled comparisons.

## Start from training data

With the [seven local packs](data.md) in place, open the dashboard:

```sh
uv run --locked waltzer pretrain
```

Press **S** to start or resume, **X** to save and stop, and **Q** to quit. Local training has no automatic cutoff. See [local pretraining](pretraining.md) for run directories and recovery, or [remote training](remote-training.md) to use a rented GPU.

[Waltzer guides](README.md)
