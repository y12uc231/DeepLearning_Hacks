"""A single decoder block. Run python -m dlhacks.tiny_lm from the repo root."""

import torch
from torch import Tensor, nn

from .attention import causal_mask, scaled_dot_product_attention
from .blocks import apply_rope, rms_norm, swiglu
from .moe import sparse_moe
from .numerics import require_finite, sequence_cross_entropy


class Expert(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return swiglu(x, self.gate.weight, self.up.weight, self.down.weight)


class TinyLM(nn.Module):
    """Token 0 is right padding. No dropout, biases, cache or capacity limit."""

    def __init__(self, vocab=32, width=24, heads=3, experts=4):
        super().__init__()
        if heads < 1 or width < 1 or width % (2 * heads):
            raise ValueError("each head needs a positive even width")
        if experts < 2:
            raise ValueError("top-2 routing needs at least two experts")
        self.heads = heads
        self.embedding = nn.Embedding(vocab, width, padding_idx=0)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.router = nn.Linear(width, experts, bias=False)
        self.experts = nn.ModuleList(Expert(width, 2 * width) for _ in range(experts))
        self.gains = nn.Parameter(torch.ones(3, width))
        self.readout = nn.Linear(width, vocab, bias=False)

    def forward(self, ids: Tensor):
        valid = ids != 0
        if not valid.any():
            raise ValueError("the batch needs a non-padding token")
        x = self.embedding(ids)
        b, t, d = x.shape
        packed = self.qkv(rms_norm(x, self.gains[0]))
        # [B,T,3,H,Dh] -> three [B,H,T,Dh] tensors
        q, k, v = packed.view(b, t, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4
        )
        keep = causal_mask(t, t, device=x.device)
        keep = keep & valid[:, None, None, :] & valid[:, None, :, None]
        context = scaled_dot_product_attention(apply_rope(q), apply_rope(k), v, keep)
        x = x + self.out(context.transpose(1, 2).reshape(b, t, d))

        # Pack only real tokens so pads cannot skew expert counts or balance loss.
        h = rms_norm(x, self.gains[1])[valid]
        routed = sparse_moe(h, self.router(h), self.experts, k=2)
        delta = torch.zeros_like(x)
        delta[valid] = routed.output
        logits = self.readout(rms_norm(x + delta, self.gains[2]))
        return logits, routed.balance_loss, routed.counts


def demo():
    torch.manual_seed(11)
    model = TinyLM()
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 0, 0]])
    inputs, targets = ids[:, :-1], ids[:, 1:]
    # Exclude unused final inputs as well as padded targets from router statistics.
    inputs = inputs.masked_fill(targets == 0, 0)
    logits, balance, counts = model(inputs)
    loss = sequence_cross_entropy(logits, targets, ignore_index=0)
    objective = require_finite(loss + 0.01 * balance, "objective")
    objective.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    print("Assignments per expert", counts.tolist())
    print(
        f"Token loss {loss.item():.4f} | balance {balance.item():.4f} | gradient norm {norm.item():.4f}"
    )


if __name__ == "__main__":
    demo()
