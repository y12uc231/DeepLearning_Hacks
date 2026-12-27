"""Three transformer building blocks with explicit weights and no hidden state."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _work_dtype(x: Tensor, *weights: Tensor) -> torch.dtype:
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise TypeError("expected floating-point activations")
    if any(w.dtype != x.dtype or w.device != x.device for w in weights):
        raise ValueError("weights must match the input dtype and device")
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Scale each [..., D] row by its inverse RMS and a learned gain [D]."""
    if x.ndim == 0 or x.size(-1) == 0 or weight.shape != (x.size(-1),):
        raise ValueError("expected x [..., D] and weight [D] with D > 0")
    dtype = _work_dtype(x, weight)
    if not torch.finfo(dtype).tiny <= eps <= torch.finfo(dtype).max:
        raise ValueError("eps must be positive, finite and representable")

    # Divide numerator and denominator by the same positive scale. Its
    # derivative cancels, and even a very large finite x can now be squared.
    z = x.to(dtype)
    floor = math.sqrt(eps)
    scale = z.detach().abs().amax(dim=-1, keepdim=True).clamp_min(floor)
    unit = z / scale
    mean_square = unit.square().mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(mean_square + (floor / scale).square())
    return (unit * inv_rms * weight.to(dtype)).to(x.dtype)


def swiglu(x: Tensor, w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> Tensor:
    """Bias-free feed-forward block. Weights use PyTorch [out, in] layout.

    x is [..., D], gate and up weights are [M, D], down is [D, M].
    """
    if x.ndim == 0 or x.size(-1) == 0 or w_gate.ndim != 2:
        raise ValueError("expected x [..., D] and gate [M, D]")
    hidden, width = w_gate.shape
    if hidden == 0 or width != x.size(-1) or w_up.shape != w_gate.shape:
        raise ValueError("gate and up must both have shape [M, D] with M > 0")
    if w_down.shape != (width, hidden):
        raise ValueError("down must have shape [D, M]")

    dtype = _work_dtype(x, w_gate, w_up, w_down)
    # A small final answer can still involve large intermediate products.
    with torch.autocast(device_type=x.device.type, enabled=False):
        z = x.to(dtype)
        gate = F.silu(F.linear(z, w_gate.to(dtype)))
        up = F.linear(z, w_up.to(dtype))
        return F.linear(gate * up, w_down.to(dtype)).to(x.dtype)


def apply_rope(x: Tensor, *, offset: int = 0, base: float = 10000.0) -> Tensor:
    """Rotate adjacent pairs (0,1), (2,3), ... of queries or keys [B,H,T,D].

    The first token has position offset. All examples share this offset.
    """
    if x.ndim != 4 or x.size(-1) == 0 or x.size(-1) % 2:
        raise ValueError("expected [B, H, T, D] with positive even D")
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a nonnegative integer")
    if not math.isfinite(base) or base <= 0:
        raise ValueError("base must be finite and positive")

    dtype = _work_dtype(x)
    length, width = x.shape[-2:]
    # Form integer positions first. Half precision can merge adjacent tokens.
    positions = torch.arange(length, device=x.device) + offset
    pairs = torch.arange(0, width, 2, device=x.device, dtype=dtype)
    inv_freq = base ** (-pairs / width)
    angles = positions.to(dtype)[:, None] * inv_freq[None, :]  # [T, D/2]
    cos, sin = angles.cos(), angles.sin()

    z = x.to(dtype)
    a, b = z[..., 0::2], z[..., 1::2]
    rotated = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return rotated.flatten(-2).to(x.dtype)
