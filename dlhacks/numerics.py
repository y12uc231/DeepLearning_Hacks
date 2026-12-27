"""Small numerical contracts. The notes explain when each convention makes sense."""

import torch
import torch.nn.functional as F
from torch import Tensor


def _wide(x: Tensor) -> Tensor:
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.float()
    if x.dtype in (torch.float32, torch.float64):
        return x
    raise TypeError("expected a real floating-point tensor")


def require_finite(x: Tensor, name: str) -> Tensor:
    """Debug a forward pass or a gradient. Inspecting values synchronizes devices."""
    bad = ~torch.isfinite(x)
    if bad.any():
        index = tuple(bad.nonzero()[0].tolist())
        raise FloatingPointError(f"{name}{index} is {x[index].item()} ({x.dtype})")
    return x


def divide_or_zero(x: Tensor, denominator: Tensor) -> Tensor:
    """Divide finite floats, giving exact zero and zero gradient at zero denominators.

    Both arguments broadcast. Use this ONLY when a zero denominator means
    'no contribution'. Tiny nonzero denominators are left alone.
    """
    x, denominator = torch.broadcast_tensors(_wide(x), _wide(denominator))
    skip = denominator == 0
    # torch.where(skip, 0, x / denominator) would still execute the division.
    return x.masked_fill(skip, 0) / denominator.masked_fill(skip, 1)


def masked_mean(
    values: Tensor, keep: Tensor, dim: int | tuple[int, ...] | None = None
) -> Tensor:
    """Mean of retained entries. An empty selection contributes zero."""
    if keep.dtype != torch.bool:
        raise TypeError("keep must be boolean")
    keep = torch.broadcast_to(keep, values.shape)
    # Multiplication by zero does not remove NaN padding.
    total = _wide(values).masked_fill(~keep, 0).sum(dim=dim)
    return total / keep.sum(dim=dim).clamp_min(1)


def entropy_from_logits(logits: Tensor, dim: int = -1) -> Tensor:
    """Shannon entropy in nats for finite logits, including saturated softmax."""
    if logits.size(dim) == 0:
        raise ValueError("the class dimension must be nonempty")
    log_p = F.log_softmax(_wide(logits), dim=dim)
    p = log_p.exp()
    # A log probability can round to -inf even with finite input near dtype limits.
    return -(p * log_p.masked_fill(p == 0, 0)).sum(dim=dim)


def sequence_cross_entropy(
    logits: Tensor, targets: Tensor, ignore_index: int = -100
) -> Tensor:
    """Average per *valid token* for aligned [B,T,C] scores and [B,T] labels.

    Callers choose any next-token shift. Targets are long class IDs or ignore_index.
    Returns a differentiable zero when there are no valid tokens.
    """
    if logits.ndim != 3 or targets.shape != logits.shape[:2] or logits.size(-1) == 0:
        raise ValueError("expected logits [B,T,C] and targets [B,T] with C > 0")
    if targets.dtype != torch.long:
        raise TypeError("targets must be torch.long")
    valid = targets != ignore_index
    # Sanitize ignored logits before log-softmax, even if their padding is NaN.
    clean = _wide(logits).masked_fill(~valid[..., None], 0.0)
    total = F.cross_entropy(
        clean.reshape(-1, clean.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    return total / valid.sum().clamp_min(1)


def standardize_group(rewards: Tensor, eps: float = 1e-6) -> Tensor:
    """Normalize the final axis of finite rewards using population variance."""
    if eps <= 0 or not rewards.ndim or rewards.size(-1) == 0:
        raise ValueError("expected positive epsilon and nonempty groups")
    work = _wide(rewards)
    variance, mean = torch.var_mean(work, dim=-1, correction=0, keepdim=True)
    return (work - mean) * torch.rsqrt(variance + eps)
