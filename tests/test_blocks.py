"""Independent formula, gradient and precision checks for transformer blocks."""

import unittest

import torch
import torch.nn.functional as F
from torch.testing import assert_close

from dlhacks.blocks import apply_rope, rms_norm, swiglu


def check_gradients(actual, expected, inputs):
    assert_close(actual, expected)
    upstream = torch.randn_like(actual)
    assert_close(
        torch.autograd.grad(actual, inputs, upstream),
        torch.autograd.grad(expected, inputs, upstream),
    )


class RMSNormTests(unittest.TestCase):
    def test_matches_pytorch_with_gradients(self):
        x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
        w = torch.randn(4, dtype=x.dtype, requires_grad=True)
        ref = F.rms_norm(x, (4,), w, eps=1e-6)
        check_gradients(rms_norm(x, w), ref, (x, w))

    def test_zero_row_has_finite_nonzero_derivative(self):
        x = torch.zeros(2, requires_grad=True)
        w = torch.tensor([1.0, 2.0])
        out = rms_norm(x, w, eps=0.25)
        assert_close(out, torch.zeros_like(x))
        out.sum().backward()
        assert_close(x.grad, 2 * w)

    def test_squaring_does_not_overflow(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                m = torch.finfo(dtype).max
                x = torch.tensor([m, -m], dtype=dtype)
                assert_close(rms_norm(x, torch.ones_like(x)), x.new_tensor([1, -1]))

    def test_invalid_gain_and_epsilon(self):
        x = torch.ones(2, 4)
        with self.assertRaises(ValueError):
            rms_norm(x, torch.ones(1, 4))
        for eps in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                rms_norm(x, torch.ones(4), eps)


class SwiGLUTests(unittest.TestCase):
    def test_matches_packed_projection_with_gradients(self):
        x, g, u, d = (
            torch.randn(*shape, dtype=torch.float64, requires_grad=True)
            for shape in [(2, 3, 4), (7, 4), (7, 4), (4, 7)]
        )
        gate, up = (x @ torch.cat([g, u]).T).chunk(2, dim=-1)
        ref = (gate * gate.sigmoid() * up) @ d.T
        check_gradients(swiglu(x, g, u, d), ref, (x, g, u, d))

    def test_large_intermediate_product_in_half_precision(self):
        x = torch.tensor([300.0], dtype=torch.float16)
        w = x.new_ones(1, 1)
        # The hidden product is 90,000, larger than the largest finite fp16.
        y = swiglu(x, w, w, w / 4)
        assert_close(y, x.new_tensor([22500.0]))

    def test_rejects_accidental_broadcasts_or_transposes(self):
        x, w = torch.ones(2, 3), torch.ones(5, 3)
        with self.assertRaises(ValueError):
            swiglu(x, w, w[:1], w.T)
        with self.assertRaises(ValueError):
            swiglu(x, w, w, w)


class RoPETests(unittest.TestCase):
    def test_complex_reference_and_gradients(self):
        x = torch.randn(2, 3, 4, 8, dtype=torch.float64, requires_grad=True)
        # Treat adjacent coordinates as real and imaginary components.
        z = torch.view_as_complex(x.reshape(2, 3, 4, 4, 2))
        freq = torch.tensor([1, 0.5, 0.25, 0.125], dtype=x.dtype)
        angles = torch.arange(5, 9)[:, None] * freq
        phase = torch.polar(torch.ones_like(angles), angles)
        ref = torch.view_as_real(z * phase).flatten(-2)
        check_gradients(apply_rope(x, offset=5, base=16), ref, (x,))

    def test_cache_matches_full_sequence_for_strided_inputs(self):
        x = torch.randn(1, 2, 6, 16)[..., ::2]
        full = apply_rope(x)
        assert_close(full[:, :, 0], x[:, :, 0])
        assert_close(full.norm(dim=-1), x.norm(dim=-1))
        chunk = apply_rope(x[:, :, 4:], offset=4)
        assert_close(chunk, full[:, :, 4:])

    def test_dot_products_depend_on_relative_positions(self):
        q, k = torch.randn(2, 1, 2, 3, 6, dtype=torch.float64)
        scores = apply_rope(q) @ apply_rope(k).transpose(-1, -2)
        shifted = apply_rope(q, offset=71) @ apply_rope(k, offset=71).transpose(-1, -2)
        assert_close(scores, shifted)

    def test_positions_stay_distinct_in_low_precision(self):
        for dtype in (torch.float16, torch.bfloat16):
            x = torch.tensor([1.0, 0.0], dtype=dtype).expand(1, 1, 2, 2)
            out = apply_rope(x, offset=4096)
            ref = apply_rope(x.double(), offset=4096).to(dtype)
            assert_close(out, ref)

    def test_invalid_shapes_or_positions(self):
        x = torch.ones(1, 1, 2, 4)
        with self.assertRaises(ValueError):
            apply_rope(x[..., :3])
        with self.assertRaises(ValueError):
            apply_rope(x, offset=-1)
        with self.assertRaises(ValueError):
            apply_rope(x, base=0)


if __name__ == "__main__":
    unittest.main()
