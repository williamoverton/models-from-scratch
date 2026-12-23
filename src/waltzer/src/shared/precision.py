"""Select CUDA compute precision without converting model weights."""

import torch


def use_bf16() -> bool:
    """Query the current device only at runtime, never during model construction."""
    return torch.cuda.get_device_capability()[0] >= 8


def amp_dtype() -> torch.dtype:
    """Select the same autocast dtype for training, scoring and sampled previews."""
    return torch.bfloat16 if use_bf16() else torch.float16


def autocast():
    """Run eligible operations in native BF16 on Ampere and later, FP16 on Turing."""
    return torch.autocast(device_type="cuda", dtype=amp_dtype())
