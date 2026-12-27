"""Single-device top-k mixture of experts. See notes/moe.md for the derivation."""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn


class MoEOutput(NamedTuple):
    output: Tensor  # [T, D], same dtype as input
    expert_indices: Tensor  # [T, k], expert ID per token and slot
    weights: Tensor  # [T, k], gate for each selected expert
    counts: Tensor  # [E], integer assignment counts
    balance_loss: Tensor  # scalar, before any loss coefficient


def sparse_moe(
    x: Tensor, logits: Tensor, experts: Sequence[nn.Module] | nn.ModuleList, k: int = 2
) -> MoEOutput:
    """Route each row of x [T, D] to k experts using raw router logits [T, E].

    Each expert maps a batch of rows [N, D] to [N, D]. Only active experts
    run. No capacity limit, padding mask, residual connection or token drops.
    For k=1, use the winner's full-softmax probability. For k>1, normalize
    just the selected logits. The caller owns all modules and loss scaling.
    """
    if x.ndim != 2 or logits.ndim != 2 or x.shape[0] != logits.shape[0]:
        raise ValueError("expected x [T, D] and logits [T, E] with matching T")
    tokens, num_experts = logits.shape
    if tokens == 0 or x.shape[1] == 0:
        raise ValueError("token count and feature dimension must be positive")
    if len(experts) != num_experts:
        raise ValueError("each router column must correspond to one expert")
    if type(k) is not int or not 1 <= k <= num_experts:
        raise ValueError("k must be an integer between 1 and the number of experts")
    if not x.is_floating_point() or not logits.is_floating_point():
        raise TypeError("x and logits must be floating-point tensors")
    if x.device != logits.device:
        raise ValueError("x and logits must be on the same device")
    if not torch.isfinite(logits).all():
        raise ValueError("router logits must be finite")

    # Promote fp16/bf16, but keep fp64 for numerical gradient checks.
    scores = logits if logits.dtype == torch.float64 else logits.float()
    probabilities = scores.softmax(dim=-1)
    selected, indices = scores.topk(k, dim=-1)
    if k == 1:
        # softmax over a single selected value would be a constant one.
        weights = probabilities.gather(1, indices)
    else:
        weights = selected.softmax(dim=-1)

    # Count assignments, not unique tokens. The fractions sum to one.
    counts = torch.bincount(indices.flatten(), minlength=num_experts)
    fractions = counts.to(scores.dtype) / (tokens * k)
    balance_loss = num_experts * (fractions * probabilities.mean(dim=0)).sum()

    # Accumulate weighted outputs in at least fp32 before casting back.
    dtype = torch.promote_types(x.dtype, scores.dtype)
    combined = torch.zeros_like(x, dtype=dtype)
    for expert_id, expert in enumerate(experts):
        rows, slots = torch.where(indices == expert_id)
        if rows.numel() == 0:
            continue
        batch = x.index_select(0, rows)
        values = expert(batch)
        if values.shape != batch.shape:
            raise ValueError(
                f"expert {expert_id} must preserve shape {tuple(batch.shape)}"
            )
        gates = weights[rows, slots].unsqueeze(-1)
        # Different experts can contribute to the same token. Sum every slot.
        combined.index_add_(0, rows, values.to(dtype) * gates)

    return MoEOutput(combined.to(x.dtype), indices, weights, counts, balance_loss)
