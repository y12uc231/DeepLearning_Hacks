# Masked attention, one row at a time

[Implementation](../dlhacks/attention.py) · [Tests](../tests/test_attention.py)

A query scores three keys. The last key gets the biggest score, but it is
padding. What should the model read? What if **every** key is padding?

## Work out the probabilities

For a set of visible positions $K$, the probability at $i \in K$ is

$$
p_i = \frac{\exp(x_i - m)}{\sum_{j \in K}\exp(x_j - m)},
\qquad m = \max_{j \in K} x_j.
$$

Hidden positions get zero. When $K$ is empty we define the entire row to be
zero, so this query contributes no value and no gradient.

| Scores | Keep | Weights | Output for values 2, 6, 99 |
|---|---|---|---|
| $0, \log 3, 1000$ | yes, yes, no | ¼, ¾, 0 | 5 |
| $1, 2, 3$ | no, no, no | 0, 0, 0 | 0 |

The visible scores in the first row give odds of 1 to 3. Subtracting their
maximum scales both terms by the same factor and keeps the largest exponential
at one. Try changing the hidden score to a million.

```python
import math
import torch
from dlhacks.attention import masked_softmax

scores = torch.tensor([[0.0, math.log(3), 1000.0], [1.0, 2.0, 3.0]])
keep = torch.tensor([[True, True, False], [False, False, False]])
p = masked_softmax(scores, keep)
torch.testing.assert_close(p @ torch.tensor([2.0, 6.0, 99.0]), torch.tensor([5.0, 0.0]))
```

### Why mask twice?

1. Replace hidden logits with negative infinity. This removes them from the
   denominator. Masking *only after* normalization would let the large hidden
   score steal probability from the visible keys.
2. Give fully hidden rows finite dummy logits **before** softmax. Otherwise
   the max subtraction would compute $-\infty - (-\infty)$. Cleaning up the
   output afterwards can leave NaNs in the backward pass.
3. Zero hidden probabilities. This discards the dummy distribution and
   blocks its gradient. A large finite negative constant alone would give a
   uniform distribution over an entirely masked row.

The implementation uses [PyTorch softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html)
in float32 for float16 and bfloat16 inputs, and preserves float64. Kept logits
must be finite. Hidden logits are discarded and can include NaNs or infinities.
For attention, **all** query, key and value entries must be finite, even
padding. For example, multiplying a zero weight by a NaN value yields NaN.
As with other matrix products, the intermediate scores must fit the compute
dtype. Upcasting cannot recover data that overflowed before the call.

## Combine causal and padding masks

For batch size $B$, heads $H$, queries $T$ and keys $S$, the score matrix has
shape `[B, H, T, S]`. Each row distributes its weight over the **last** axis.
The result is a weighted sum of value vectors.

$$
A = \operatorname{masked\_softmax}\!\left(\frac{QK^\top}{\sqrt{D}},\ \text{keep}\right),
\qquad Y = AV.
$$

Start with equal scores. Each query averages the visible values, making it
easy to check the answer without inspecting any model weights.

```python
import torch
from dlhacks.attention import causal_mask, scaled_dot_product_attention

q = k = torch.zeros(1, 1, 4, 2)
v = torch.tensor([2.0, 6.0, 7.0, 99.0]).reshape(1, 1, 4, 1)
valid = torch.tensor([[True, True, True, False]])
key_keep = valid[:, None, None, :]  # [B, 1, 1, S]
query_keep = valid[:, None, :, None]  # [B, 1, T, 1]
keep = causal_mask(4, 4, device=q.device) & key_keep & query_keep
y = scaled_dot_product_attention(q, k, v, keep)
torch.testing.assert_close(y.flatten(), torch.tensor([2.0, 4.0, 5.0, 0.0]))
```

Without `query_keep` the fourth query would also return 5. Key padding alone
only prevents the value 99 from being read. A bare `[B, S]` mask aligns its
first dimension with **queries** under broadcasting, a particularly easy bug
to miss when $B = T$.

## Decode with a key/value cache

Suppose three old keys are cached and two new tokens arrive. Keys now occupy
positions 0–4, while queries occupy positions 3–4. The first new query may
see its own key and three earlier keys. It must still exclude key 4.

```python
from dlhacks.attention import causal_mask

keep = causal_mask(query_len=2, key_len=5, offset=3)
assert keep.int().tolist() == [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]
```

Here `offset = S - T` because keys consist of the cached prefix followed by
the new chunk. For different cache lengths in one batch, compare per-example
position tensors instead. PyTorch's rectangular `is_causal=True` uses upper-left
alignment, which would allow only key 0 for the first query. Pass the explicit
boolean mask as `attn_mask=keep` to
[PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
for this cached case. Its boolean convention is also `True = keep`.

## Interview checks

**Why divide by the square root of the head dimension?** For independent,
zero-mean, unit-variance components, a dot product of length $D$ has variance
$D$. Scaling brings its standard deviation back to one and reduces softmax
saturation. See [Vaswani et al., section 3.2.1](https://arxiv.org/abs/1706.03762).

**Why is summing the probabilities a weak gradient test?** Each nonempty row
sums to one, so the derivative of that sum is zero. Weight the outputs
unequally. For upstream gradient $g$, the gradient of a visible logit is
$p_i(g_i - \sum_j p_j g_j)$. With weights (½, ½) and $g=(1,3)$, expect
(−½, ½). The tests also cover a fully hidden row with nonzero upstream gradient.
See [PyTorch's explanation of invalid operations in autograd](https://docs.pytorch.org/docs/stable/notes/autograd.html#division-by-zero-in-autograd).

**Why use a fused kernel in training?** This reference materializes scores
and probabilities with $BHTS$ entries each. It also checks tensor values in
Python, which can synchronize an accelerator. PyTorch's built-in attention
can select a more memory-efficient implementation when available.
