# RMSNorm, SwiGLU and rotary position embeddings

[Implementation](../dlhacks/blocks.py) · [Tests](../tests/test_blocks.py) · [Attention and caching](attention.md)

In a pre-norm decoder, RMSNorm scales the input to each branch. After the
query and key projections, RoPE encodes position before attention. A separate
feed-forward branch can use SwiGLU. The examples isolate these operations so
you can check each one by hand.

## RMSNorm scales each token independently

For a token with $D$ features and a learned gain $w$ of shape `[D]`,

$$
y_i = w_i \frac{x_i}{\sqrt{\epsilon + \frac{1}{D}\sum_j x_j^2}}.
$$

Use the **last axis** of `[batch, time, features]`. Averaging over time would
let later tokens affect earlier ones. RMSNorm preserves a constant nonzero row
up to scaling. LayerNorm subtracts its mean, so the same row becomes zero
before the affine transform. [Zhang & Sennrich, Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).

For $(1,2)$ the mean square is 2.5. Pick $\epsilon=1.5$ just for this example
to make the denominator exactly 2.

```python
import torch
from dlhacks.blocks import rms_norm

x = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
y = rms_norm(x, torch.tensor([2.0, 3.0]), eps=1.5)
torch.testing.assert_close(y, torch.tensor([[1.0, 3.0], [0.0, 0.0]]))
```

**Why rescale before squaring?** Even float32 can overflow when squaring
large bfloat16 values. Divide the numerator and denominator by
$s=\max(\max_i |x_i|,\sqrt{\epsilon})$. Compute the mean square of $x/s$
and add $(\sqrt{\epsilon}/s)^2$ inside the square root. The scale cancels
algebraically, so treating it as a constant during backpropagation preserves
the derivative. The implementation defaults to $\epsilon=10^{-6}$. Pass the
same epsilon when comparing with [PyTorch RMSNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html).

## SwiGLU has three weight matrices

Use row vectors and the [PyTorch linear layer layout](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.linear.html).
Each matrix stores output features first.

| Projection | Weight | Result |
| --- | --- | --- |
| Gate | `[M, D]` | $g=xW_g^\top$ |
| Up | `[M, D]` | $u=xW_u^\top$ |
| Down | `[D, M]` | $y=(\operatorname{SiLU}(g)\odot u)W_d^\top$ |

Only the gate receives [SiLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.silu.html),
where $\operatorname{SiLU}(g) = g\,\sigma(g)$. Swapping the projections changes
the result. With a packed `[2*M, D]` weight, check which half is the gate
before calling `chunk(2, dim=-1)` on the projected features.
[Shazeer, GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202).

```python
import torch
from dlhacks.blocks import swiglu

x = torch.tensor([[1.0, 2.0]])
gate = torch.tensor([[1.0, 0.0]])  # selects 1
up = torch.tensor([[0.0, 1.0]])  # selects 2
down = torch.tensor([[1.0], [-1.0]])
y = swiglu(x, gate, up, down)
torch.testing.assert_close(y, torch.tensor([[1.4621172, -1.4621172]]))
```

The product of two hidden activations can exceed float16 range even when
the final projection fits. These reference functions compute in float32 for
float16 or bfloat16 inputs, preserve float64, and return the original dtype.
Use finite inputs and matching weight dtypes. Intermediate results must fit
the compute dtype and final values must fit the output dtype.

## RoPE rotates adjacent features inside a head

For `[B, H, T, D]`, pair $(0,1), (2,3), \ldots$ along the even head width $D$.
For pair $j$ at absolute token position $p$, set
$\theta=p\,\mathrm{base}^{-2j/D}$ and rotate its coordinates $(a,b)$.

$$
(a',b')=(a\cos\theta-b\sin\theta,\ a\sin\theta+b\cos\theta).
$$

With $D=4$ and base 10000, the angles at position 1 are 1 and 0.01 radians.
Position zero leaves every coordinate unchanged. Check the checkpoint's
convention. Pairing the first half with the second half would use $(0,2)$
and $(1,3)$ here, requiring a corresponding permutation of the projected
features. [Su et al., RoFormer](https://arxiv.org/abs/2104.09864).

**Cached decoding.** Rotate queries and new keys at their absolute positions.
Store rotated keys and leave cached keys untouched. Values stay unrotated in
this convention. For a contiguous cache starting at position zero, the offset
equals the number of earlier tokens.

```python
import torch
from dlhacks.blocks import apply_rope

k = torch.arange(20.0, dtype=torch.float32).reshape(1, 1, 5, 4)
cached = apply_rope(k[:, :, :3])
new = apply_rope(k[:, :, 3:], offset=3)
torch.testing.assert_close(torch.cat([cached, new], dim=2), apply_rope(k))
```

Build positions as integers. Bfloat16 already rounds position 257 to 256.
This function shares one offset across a batch. Different prefix lengths
need per-example positions. With an evicting cache, track the absolute token
count separately from the number of keys still stored.

## Interview checks

**What is the RMSNorm gradient at a zero input?** The output is zero, but
the Jacobian is diagonal with entries $w_i / \sqrt{\epsilon}$. The positive
epsilon matters for both values and gradients.

**How wide should SwiGLU be to match a two-matrix MLP of width $4D$?**
Ignoring biases, equate $3DM=8D^2$. This gives $M=8D/3$ before rounding
for hardware efficiency.

**Why does RoPE encode relative position?** Rotations preserve length and
$R_m^\top R_n = R_{n-m}$. The score $(R_m q)^\top(R_n k)$ therefore depends
on the position difference when content is fixed. Shift both offsets by 71
and the scores should agree up to rounding. The tests check this property
and compare the rotation and its gradients with complex multiplication.
