"""Single-token CUDA residual update for cached Waltzer inference."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual(x, branch, scale, gate, output, eps: tl.constexpr, width: tl.constexpr, block: tl.constexpr):
    """Normalize one branch across its hidden dimension and gate the write."""
    col = tl.arange(0, block)
    valid = col < width
    values = tl.load(branch + col, valid, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(values * values, axis=0) / width + eps)
    update = values * inv_rms * tl.load(scale + col, valid, other=0.0).to(tl.float32)
    amount = tl.sigmoid(tl.load(gate).to(tl.float32))
    residual = tl.load(x + col, valid, other=0.0).to(tl.float32)
    tl.store(output + col, residual + amount * update, valid)


def decode_residual(x: torch.Tensor, branch: torch.Tensor, norm: torch.nn.RMSNorm,
                    gate: torch.Tensor) -> torch.Tensor:
    """Fuse post-normalization, sigmoid and residual addition for one [1, 1, width] token."""
    width = x.size(-1)
    output = torch.empty_like(x)
    _residual[(1,)](x, branch, norm.weight, gate, output, norm.eps, width,
                    triton.next_power_of_2(width), enable_fp_fusion=True)
    return output
