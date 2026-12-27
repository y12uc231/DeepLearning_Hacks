# Deep Learning Hacks

A PyTorch interview workbook for the details that change an answer. Each chapter has a worked example, an implementation you can rewrite from memory, and tests that try to break it.

**Start with this puzzle.** A query can see none of its keys. Softmax over only negative infinities gives NaNs. Replacing them with the same large negative number gives a uniform distribution. What should the output and the gradient be? [Work through the row](notes/attention.md#why-mask-twice) and then implement it.

## Four practice sessions

| Session | Implement from memory | Failure to reproduce | Reference | Tests |
| --- | --- | --- | --- | --- |
| [1 · Numerical stability](notes/numerics.md) | Safe division, masked mean, entropy, token cross entropy and group normalization | The loss is finite but the gradient is NaN | [numerics.py](dlhacks/numerics.py) | [Cases](tests/test_numerics.py) |
| [2 · Attention](notes/attention.md) | Masked softmax, causal masking and scaled dot-product attention | A padded key captures probability or a cached query sees only the first key | [attention.py](dlhacks/attention.py) | [Cases](tests/test_attention.py) |
| [3 · Transformer blocks](notes/blocks.md) | RMSNorm, SwiGLU and RoPE | Squaring overflows or rotary positions restart at each chunk | [blocks.py](dlhacks/blocks.py) | [Cases](tests/test_blocks.py) |
| [4 · Sparse MoE](notes/moe.md) | Route, gather, weight, add and measure expert load | Top-1 gates get zero gradient or top-2 writes overwrite each other | [moe.py](dlhacks/moe.py) | [Cases](tests/test_moe.py) |

For each session, write the input shapes and the reduction axis first. Spend 15 minutes coding, 5 minutes constructing a counterexample and 5 minutes explaining what the backward pass should do. Use the tests as the specification.

## Run locally

Use Python 3.10+ and PyTorch. Everything runs on CPU without a model download. From the repository root on macOS or Linux,

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m dlhacks.tiny_lm
```

For just one topic, run `python -m unittest discover -s tests -p 'test_attention.py' -v`.

## Put the pieces together

[The tiny decoder](dlhacks/tiny_lm.py) runs a forward and backward pass on two toy sequences. It applies pre-normalization, rotary causal attention, two residual additions, a top-2 mixture of SwiGLU experts and a next-token loss. There are no pretrained weights.

The sample has four valid next-token targets in one sequence and two in the other. Predict these invariants before running it.

- Expert counts sum to **12** because six tokens each choose two experts. Padding gets no assignments.
- Changing a future token leaves all earlier logits unchanged.
- Appending right padding leaves valid logits and the balancing loss unchanged.
- The language loss alone sends a gradient through the top-2 gates.

[Integration tests](tests/test_tiny_lm.py) check all four. As a debugging exercise, remove the causal mask, index padded tokens into the router, or replace `index_add_` with a write. Predict which test fails first.

## Conventions worth stating out loud

- A boolean mask uses `True` for a position that participates. A row with no visible keys returns zeros. APIs differ on mask polarity.
- The last dimension holds features or classes. Token scores are `[batch, time, vocabulary]`. Attention uses `[batch, heads, time, head_width]`.
- Low-precision inputs use wider arithmetic for sensitive steps. Widening cannot recover values that already overflowed. Some checks synchronize the device.
- These are single-device teaching implementations. They intentionally expose the score matrix and the loop over experts. For optimized attention compare with [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

Tested on CPU with Python 3.12 and PyTorch 2.16.
