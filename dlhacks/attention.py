"""A small, inspectable attention implementation. All boolean masks use True = keep."""

import math

import torch
from torch import Tensor


def _work_dtype(x: Tensor) -> torch.dtype:
    if x.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if x.dtype in (torch.float32, torch.float64):
        return x.dtype
    raise TypeError("expected float16, bfloat16, float32 or float64")


def masked_softmax(logits: Tensor, keep: Tensor, dim: int = -1) -> Tensor:
    """Normalize over kept entries, preserving the input shape and dtype.

    A boolean mask must broadcast *to* logits. Kept logits must be finite.
    Masked logits may contain anything, including NaN. A fully masked slice
    has exactly zero probabilities and contributes zero gradient.
    """
    dtype = _work_dtype(logits)
    if keep.dtype != torch.bool:
        raise TypeError("keep must be a boolean tensor")
    if keep.device != logits.device:
        raise ValueError("keep and logits must be on the same device")
    keep = torch.broadcast_to(keep, logits.shape)
    if not (torch.isfinite(logits) | ~keep).all():
        raise ValueError("kept logits must be finite")

    # -inf gives excluded entries zero probability on each nonempty row.
    scores = logits.masked_fill(~keep, -torch.inf)
    # Softmax of all -inf would subtract -inf from itself. Give empty rows
    # finite inputs *before* softmax, then discard their temporary weights.
    empty = ~keep.any(dim=dim, keepdim=True)
    safe = scores.masked_fill(empty, 0)
    weights = torch.softmax(safe, dim=dim, dtype=dtype)
    return weights.masked_fill(~keep, 0).to(logits.dtype)


def causal_mask(
    query_len: int, key_len: int, *, offset: int = 0, device=None
) -> Tensor:
    """Return [T, S] with key j visible to query i when j <= offset + i.

    Keys start at position zero. Set offset to the number of cached tokens
    preceding the first query in an incremental decoding step.
    """
    if min(query_len, key_len, offset) < 0:
        raise ValueError("lengths and offset must be nonnegative")
    query_positions = torch.arange(query_len, device=device) + offset
    key_positions = torch.arange(key_len, device=device)
    return key_positions[None, :] <= query_positions[:, None]


def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, keep: Tensor | None = None
) -> Tensor:
    """Compute attention from q [B,H,T,D], k [B,H,S,D], v [B,H,S,V].

    Returns [B,H,T,V]. The optional boolean mask broadcasts to [B,H,T,S].
    All three inputs must be finite, including padding. This teaching version
    materializes the score matrix and omits dropout and projection layers.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k and v must each have four dimensions")
    if q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3]:
        raise ValueError("batch, head and key/value sequence sizes must match")
    if q.size(-1) != k.size(-1) or q.size(-1) == 0:
        raise ValueError("q and k must have the same positive head dimension")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise TypeError("q, k and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k and v must be on the same device")
    dtype = _work_dtype(q)
    if not all(torch.isfinite(x).all() for x in (q, k, v)):
        raise ValueError("q, k and v must be finite")

    if keep is None:
        keep = torch.tensor(True, device=q.device)
    # Disable autocast so matmul also honors the wider accumulation dtype.
    with torch.autocast(device_type=q.device.type, enabled=False):
        scores = (q.to(dtype) @ k.to(dtype).transpose(-2, -1)) / math.sqrt(q.size(-1))
        weights = masked_softmax(scores, keep)
        return (weights @ v.to(dtype)).to(q.dtype)
