"""Check the teaching implementation against PyTorch and hand-computed cases."""

import math
import unittest

import torch
import torch.nn.functional as F
from torch.testing import assert_close

from dlhacks.attention import causal_mask, masked_softmax, scaled_dot_product_attention


class MaskedSoftmaxTests(unittest.TestCase):
    def test_worked_example(self):
        x = torch.tensor([[0.0, math.log(3), 1000.0], [1.0, 2.0, 3.0]])
        keep = torch.tensor([[True, True, False], [False, False, False]])
        expected = torch.tensor([[0.25, 0.75, 0.0], [0.0, 0.0, 0.0]])
        assert_close(masked_softmax(x, keep), expected)

    def test_broadcast_nonfinal_dimension_and_gradients(self):
        x = torch.randn(2, 4, 3, dtype=torch.float64, requires_grad=True)
        keep = torch.tensor([True, False, False, True])[:, None]
        actual = masked_softmax(x, keep, dim=1)
        expected = F.softmax(x.masked_fill(~keep, -torch.inf), dim=1)
        assert_close(actual, expected)
        upstream = torch.randn_like(x)
        assert_close(
            torch.autograd.grad(actual, x, upstream)[0],
            torch.autograd.grad(expected, x, upstream)[0],
        )

    def test_masked_nonfinite_and_empty_rows_have_zero_gradient(self):
        x = torch.tensor(
            [[0.0, 0.0, torch.nan], [torch.inf, -torch.inf, torch.nan]],
            requires_grad=True,
        )
        keep = torch.tensor([[True, True, False], [False, False, False]])
        probs = masked_softmax(x, keep)
        assert_close(probs, torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]))
        probs.backward(torch.tensor([[1.0, 3.0, 5.0], [1.0, 2.0, 3.0]]))
        expected = torch.tensor([[-0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
        assert_close(x.grad, expected, rtol=0, atol=0)

    def test_extreme_logits(self):
        keep = torch.tensor([[True, True, True], [True, False, False]])
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                m = torch.finfo(dtype).max
                x = torch.tensor(
                    [[m, m, -m], [-m, m, -m]], dtype=dtype, requires_grad=True
                )
                probs = masked_softmax(x, keep)
                expected = x.new_tensor([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
                assert_close(probs, expected, rtol=0, atol=0)
                probs[:, 0].sum().backward()
                grad = x.new_tensor([[0.25, -0.25, 0.0], [0.0, 0.0, 0.0]])
                assert_close(x.grad, grad, rtol=0, atol=0)

    def test_empty_axis(self):
        x = torch.empty(2, 0, requires_grad=True)
        probs = masked_softmax(x, torch.tensor(True))
        self.assertEqual(probs.shape, x.shape)
        probs.sum().backward()
        self.assertEqual(x.grad.shape, x.shape)

    def test_invalid_inputs(self):
        for invalid in (torch.nan, torch.inf, -torch.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                masked_softmax(torch.tensor([invalid]), torch.tensor(True))
        with self.assertRaises(TypeError):
            masked_softmax(torch.ones(2), torch.ones(2))
        with self.assertRaises(TypeError):
            masked_softmax(torch.arange(3), torch.tensor(True))
        # Broadcasting must never enlarge the logits.
        with self.assertRaises(RuntimeError):
            masked_softmax(torch.ones(1, 3), torch.ones(2, 3, dtype=torch.bool))


class AttentionTests(unittest.TestCase):
    def test_matches_pytorch_forward_and_backward(self):
        q = torch.randn(2, 3, 2, 4, dtype=torch.float64, requires_grad=True)
        k = torch.randn(2, 3, 5, 4, dtype=torch.float64, requires_grad=True)
        v = torch.randn(2, 3, 5, 6, dtype=torch.float64, requires_grad=True)
        key_valid = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
        keep = key_valid[:, None, None, :] & causal_mask(2, 5, offset=3)
        for mask in (None, keep):
            actual = scaled_dot_product_attention(q, k, v, mask)
            expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            assert_close(actual, expected)
            upstream = torch.randn_like(actual)
            assert_close(
                torch.autograd.grad(actual, (q, k, v), upstream),
                torch.autograd.grad(expected, (q, k, v), upstream),
            )

    def test_zero_output_and_gradients_for_excluded_queries(self):
        q, k, v = (torch.randn(1, 1, 2, 3, requires_grad=True) for _ in range(3))
        keep = torch.tensor([[True, True], [False, False]])
        out = scaled_dot_product_attention(q, k, v, keep)
        self.assertTrue(torch.equal(out[..., 1, :], torch.zeros_like(out[..., 1, :])))
        out[..., 1, :].sum().backward()
        for x in (q, k, v):
            self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_cached_chunk_matches_full_sequence(self):
        q, k, v = (torch.randn(1, 2, 5, 4) for _ in range(3))
        cache_mask = causal_mask(2, 5, offset=3)
        self.assertEqual(cache_mask.tolist(), [[True] * 4 + [False], [True] * 5])
        chunk = scaled_dot_product_attention(q[:, :, 3:], k, v, cache_mask)
        full = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        assert_close(chunk, full[:, :, 3:])

    def test_float16_dot_products_can_exceed_float16_range(self):
        q = torch.full((1, 1, 1, 2), 1000.0, dtype=torch.float16)
        k = torch.cat([q, -q], dim=2)
        v = torch.tensor([[[[7.0], [2.0]]]], dtype=q.dtype)
        assert_close(scaled_dot_product_attention(q, k, v), v[:, :, :1])

    def test_bad_shapes_and_nonfinite_values(self):
        x = torch.ones(1, 1, 2, 4)
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(x, x, x[:, :, :1])
        with self.assertRaises(ValueError):
            scaled_dot_product_attention(x, x[..., :3], x)
        with self.assertRaisesRegex(ValueError, "finite"):
            scaled_dot_product_attention(x, x, x * torch.nan, torch.tensor(False))
        with self.assertRaises(ValueError):
            causal_mask(2, 5, offset=-1)


if __name__ == "__main__":
    unittest.main()
