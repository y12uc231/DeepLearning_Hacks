# Sparse mixture of experts

A router makes two decisions for each token. **Which experts run?** The indices determine where to send the token. **How much does each answer count?** The continuous gate weights determine the output and carry gradients back to the router.

[Read the implementation](../dlhacks/moe.py) · [Inspect the tests](../tests/test_moe.py)

## Follow two tokens through four experts

Let each token have one feature. Send $x_0=2$ and $x_1=4$ to their top two experts. Expert $i$ returns $(i+1)x$. The router logits are the natural logs of the numbers in the second column.

| Token | Relative scores before taking logs | Expert IDs | Selected weights | Weighted output |
| --- | --- | --- | --- | --- |
| 0 | 6, 2, 1, 1 | 0, 1 | 6/8, 2/8 | $0.75(2)+0.25(4)=2.5$ |
| 1 | 1, 3, 5, 1 | 2, 1 | 5/8, 3/8 | $0.625(12)+0.375(8)=10.5$ |

Expert 1 receives both rows. Expert 3 receives neither. Replacing token 0 with the last weighted contribution would give 1 instead of 2.5. This is why the combine step **adds** contributions.

```python
import torch
from torch import nn
from dlhacks.moe import sparse_moe

x = torch.tensor([[2.0], [4.0]])
logits = (
    torch.tensor([[6.0, 2.0, 1.0, 1.0], [1.0, 3.0, 5.0, 1.0]]).log().requires_grad_()
)
experts = nn.ModuleList(nn.Linear(1, 1, bias=False) for _ in range(4))
with torch.no_grad():
    for i, expert in enumerate(experts):
        expert.weight.fill_(i + 1)

result = sparse_moe(x, logits, experts, k=2)
print(result.output.flatten().tolist())  # approximately [2.5, 10.5]
print(result.counts.tolist())  # [1, 2, 1, 0]
loss = result.output.square().mean() + 0.01 * result.balance_loss
loss.backward()
print(logits.grad)  # gradients through the gates and balance loss
```

In a model, replace the hand-set logits with `router(x)` from an `nn.Linear(D, E)` and register the router and `nn.ModuleList` on the parent module. Use your task loss in place of the squared output. The coefficient 0.01 is illustrative.

## Route, dispatch, combine

For $T$ tokens, width $D$ and $E$ experts, the input has shape $[T,D]$ and the router logits $z$ have shape $[T,E]$. Define $p_t=\mathrm{softmax}(z_t)$ and let $I_{ts}$ be the expert ID in slot $s$ of token $t$. For $k>1$ the implementation follows the selected-logit softmax used in [Mixtral, section 2](https://arxiv.org/html/2401.04088v1).

$$
g_{ts}=\frac{\exp z_{t,I_{ts}}}{\sum_{r=1}^{k}\exp z_{t,I_{tr}}},
\qquad
y_t=\sum_{s=1}^{k}g_{ts} F_{I_{ts}}(x_t).
$$

1. **Route.** Run `topk` on logits along the expert axis. Both IDs and gates have shape `[T, k]`. Computing softmax directly on selected logits avoids dividing by a small probability sum. Full probabilities also feed the balance loss.
2. **Dispatch.** For each expert, `rows, slots = torch.where(indices == expert_id)` retrieves both coordinates. Gather `x[rows]`, run the expert once on that batch, and skip idle experts. The expert must return a tensor of the same shape.
3. **Combine.** Select `weights[rows, slots]` and insert a final singleton axis for broadcasting over features. Accumulate weighted rows with [`index_add_`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.index_add_.html). Each token receives exactly $k$ contributions.

### The top-1 gradient trap

For one selected logit, `softmax([z])` is always `[1]`. Its derivative is zero, and integer expert IDs carry no gradient. The task loss then supplies no learning signal to the router through this layer.

For $k=1$ this implementation keeps the winner's probability from the **full** softmax, as in [Switch Transformers, section 2.1](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf). For a fixed winner $i$ and more than one expert, $\partial p_i/\partial z_i=p_i(1-p_i)$. If $p_i=0.75$ and the expert returns 4, the layer returns 3 and the derivative with respect to the winning logit is 0.75. A consequence is that top-1 outputs scale with router confidence.

### What does balanced routing mean?

Counts measure actual work. Mean probabilities measure the router's preference. Define

$$
f_i=\frac{\mathrm{count}_i}{Tk},\qquad
P_i=\frac{1}{T}\sum_t p_{ti},\qquad
L_{\mathrm{bal}}=E\sum_i f_i P_i.
$$

This extends [Switch equations 4–6](https://www.jmlr.org/papers/volume23/21-0998/21-0998.pdf) by counting all $Tk$ assignments. Counts are discrete. Gradients flow through $P$. In the example $f=(0.25,0.5,0.25,0)$ and $P=(0.35,0.25,0.30,0.10)$, giving $L_{\mathrm{bal}}=1.15$. Uniform counts give 1. A loss close to 1 alone cannot certify even loads. Inspect idle experts and peak counts too.

## Implementation traps

- **Padding.** Flatten only valid tokens from `[batch, time, D]` before routing. Padding can distort expert counts. An empty batch makes the mean probability undefined, so the function rejects it.
- **Precision.** Router normalization and weighted sums use at least float32. Casting already rounded logits cannot recover lost precision. Compute the router projection in float32 when close decisions matter.
- **Ties.** [`torch.topk`](https://docs.pytorch.org/docs/stable/generated/torch.topk.html) can choose different IDs for tied scores. Keep a clear margin between selected and excluded scores during finite-difference checks.
- **Scaling.** The loop evaluates $Tk$ expert rows, yet it scans $Tk$ assignments for each expert. The finite-value check and dynamic indexing can synchronize a GPU. Production implementations often group assignments by expert, use batched kernels and exchange token rows across devices. This example has no capacity limit or dropped tokens.

## Interview questions

**Why can a dense reference disagree with a correct sparse implementation?** A dense reference runs each expert on all rows. Training-mode batch normalization changes the batch statistics, and dropout can sample different masks. Compare deterministic row-wise experts with the same weights first.

**For top-2 routing, can a losing expert's logit receive a gradient?** For fixed selected IDs, the task loss depends only on the two selected logits. The balance term uses the full softmax and may send a gradient to a losing logit. An idle expert's own parameters have no path through that batch.

**How would you catch a bug that swaps the two gate slots?** Use different expert functions and unequal weights. Equal weights hide the mistake. Check the hand-computed outputs, then compare gradients of the input, router logits and expert parameters against a dense reference.

Run the checks from the repository root.

```sh
python -m unittest discover -s tests -p 'test_moe.py' -v
```
