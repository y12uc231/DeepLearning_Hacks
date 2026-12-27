# The loss is finite. Why are the gradients NaN?

[Code](../dlhacks/numerics.py) · [Tests](../tests/test_numerics.py)

## Predict the numbers before running this

```python
import torch
from dlhacks.numerics import divide_or_zero

x = torch.tensor([2.0, 3.0], requires_grad=True)
d = torch.tensor([0.0, -2.0])
bad = torch.where(d == 0, 0.0, x / d)
good = divide_or_zero(x, d)

for y in (bad, good):
    print(y.tolist(), torch.autograd.grad(y.sum(), x)[0].tolist())
```

Both forward passes produce `[0, -1.5]`. The first gradient is `[nan, -0.5]`.
The second is `[0, -0.5]`. Python evaluates the division before calling
`where`. Its backward rule divides the incoming gradient by the denominator.
Even a zero upstream gradient becomes $0/0$ on the discarded branch.

Fix invalid inputs **before** the operation. In this example the contract says
a missing ratio contributes zero, so we evaluate $0/1$ for that entry.
If a zero denominator signals a bug, raise an error instead. Adding epsilon
to every denominator changes correct answers and moves the singularity.

## Failure cases to recognize

| Symptom | Reproduce it | What to change |
| --- | --- | --- |
| Overflow in a softmax | Exponentiate 1000 in float32 | Subtract the row maximum before exponentiation. Handle [fully masked rows](attention.md) separately. |
| Infinite log loss | Take the log after a class probability rounds to zero | Use `F.log_softmax` or `F.cross_entropy` on raw logits. |
| A binary classifier saturates | Evaluate `log(1 - sigmoid(80))` | Use `F.binary_cross_entropy_with_logits`. For target $y$, the stable loss is $\max(x,0)-xy+\log(1+e^{-|x|})$. |
| Entropy becomes NaN | Multiply zero by its log | Use log-softmax and assign the limiting value zero to zero-mass terms. |
| A finite forward pass yields infinite gradients | Differentiate $\sqrt{x}$ at zero | For norm stabilization use $\sqrt{x+\epsilon}$ where the model permits it. Adding epsilon outside leaves the derivative singular. |
| A singleton group gives a NaN standard deviation | Estimate sample variance with denominator $n-1=0$ | Choose population variance for within-group scaling. A group of one then has zero signal. |
| Masked values still corrupt a sum | Multiply NaN padding by zero | Fill excluded values before reducing. Expand a broadcast mask before counting valid elements. |
| A long half-precision sum overflows | Sum 100,000 fp16 ones into fp16 | Accumulate and normalize in float32. Upcast before squaring or multiplying as well. |
| Tiny differences vanish | Evaluate `log(1+x)` or `exp(x)-1` near zero | Use `torch.log1p(x)` or `torch.expm1(x)`. |
| All labels are padding | Average cross entropy over zero targets | Sum first, then divide by a count clamped to at least one. Skip the optimizer step if the entire update has no signal. |

A zero loss does not guarantee unchanged weights. Adam momentum and decoupled weight
decay can still move parameters. Replacing NaNs with zeros after a bad operation
can also leave its backward calculation invalid.

## Find the first broken tensor

```python
import torch
from dlhacks.numerics import require_finite, sequence_cross_entropy

torch.manual_seed(7)
model = torch.nn.Sequential(torch.nn.Embedding(8, 12), torch.nn.Linear(12, 8))
tokens = torch.tensor([[1, 2, 3, 4], [1, 5, 0, 0]])
labels = tokens.masked_fill(tokens == 0, -100)

with torch.autograd.detect_anomaly():
    logits = require_finite(model(tokens), "logits")
    # Position t predicts token t+1. Shift once, including the padding mask.
    loss = sequence_cross_entropy(logits[:, :-1], labels[:, 1:])
    require_finite(loss, "loss").backward()

for name, param in model.named_parameters():
    if param.grad is not None:
        require_finite(param.grad, name + ".grad")
```

1. Freeze a failing batch and seed. Check indices, masks and valid token counts.
2. Compare the same batch in full precision. If that helps, inspect the first
   low-precision product or reduction that differs.
3. If outputs are finite, inspect gradients. Wrap the **forward and backward**
   in anomaly detection to get the forward traceback. These checks cost time
   and can synchronize accelerators.
4. With AMP gradient scaling, unscale once after the last accumulation step,
   then inspect or clip gradients before the optimizer step. Clipping cannot
   repair a NaN. Check parameters and optimizer state after the step too.

## Interview follow-ups

**One microbatch has one token and loss 2. Another has nine tokens with mean
loss 4. What loss should you optimize?** A token-weighted objective gives
$(2 + 9×4)/10=3.8$. Averaging the two means gives 3.0. Backpropagate each
microbatch's summed valid losses divided by the total valid count for the
whole update, or scale its mean by its share of tokens. With distributed
gradient averaging, account for the global count and the averaging factor.

**What happens to a constant reward group?** Centering makes every advantage
zero. A positive epsilon keeps the denominator finite. There is no relative
preference to learn from those samples.

**Why can an entropy computation fail after using stable softmax?** Stability
against overflow does not prevent underflow. Very unlikely outcomes can
round to zero. Evaluate log probabilities directly and handle zero mass.

## References

PyTorch documents [division by zero in autograd](https://docs.pytorch.org/docs/stable/notes/autograd.html#division-by-zero-in-autograd),
[numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html),
[log-softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html),
[binary cross entropy with logits](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
and [mixed precision gradient clipping](https://docs.pytorch.org/docs/stable/notes/amp_examples.html#gradient-clipping).
