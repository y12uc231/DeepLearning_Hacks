import unittest

import torch
from torch.nn import functional as F
from torch.testing import assert_close

from dlhacks.numerics import (
    divide_or_zero,
    entropy_from_logits,
    masked_mean,
    require_finite,
    sequence_cross_entropy,
    standardize_group,
)


class NumericsTests(unittest.TestCase):
    def test_where_after_divide_can_poison_backward(self):
        x = torch.tensor([2.0, 3.0], requires_grad=True)
        d = torch.tensor([0.0, -2.0], requires_grad=True)
        bad = torch.where(d == 0, 0, x / d)
        self.assertTrue(torch.isfinite(bad).all())
        self.assertTrue(torch.isnan(torch.autograd.grad(bad.sum(), x)[0][0]))
        good = divide_or_zero(x, d)
        assert_close(good, torch.tensor([0.0, -1.5]))
        good.sum().backward()
        assert_close(x.grad, torch.tensor([0.0, -0.5]))
        assert_close(d.grad, torch.tensor([0.0, -0.75]))

    def test_broadcast_and_preserve_small_signed_denominators(self):
        x = torch.ones(2, 1, dtype=torch.double)
        d = torch.tensor([0.0, 1e-9, -1e-9], dtype=torch.double)
        assert_close(
            divide_or_zero(x, d),
            torch.tensor([[0.0, 1e9, -1e9]] * 2, dtype=torch.double),
        )

    def test_masked_mean_counts_broadcast_elements(self):
        x = torch.tensor(
            [[1.0, 3.0, float("nan")], [5.0, 7.0, float("inf")]], requires_grad=True
        )
        keep = torch.tensor([True, True, False])
        assert_close(masked_mean(x, keep), torch.tensor(4.0))
        assert_close(masked_mean(x, keep, 0), torch.tensor([3.0, 5.0, 0.0]))
        masked_mean(x, keep).backward()
        assert_close(x.grad, torch.tensor([[0.25, 0.25, 0.0]] * 2))

    def test_entropy_saturation_and_shift(self):
        x = torch.tensor([[3e38, -3e38], [0.0, 0.0]], requires_grad=True)
        h = entropy_from_logits(x)
        assert_close(h, torch.tensor([0.0, 2.0]).clamp_min(1).log())
        h.sum().backward()
        assert_close(x.grad, torch.zeros_like(x))
        z = torch.tensor([[-3.0, 2.0, 6.0]], dtype=torch.double, requires_grad=True)
        assert_close(
            entropy_from_logits(z + 10000.0),
            torch.distributions.Categorical(logits=z).entropy(),
        )
        self.assertTrue(torch.autograd.gradcheck(entropy_from_logits, (z,)))

    def test_next_token_shift_and_padding(self):
        z = torch.randn(2, 4, 5, dtype=torch.double, requires_grad=True)
        y = torch.tensor([[1, 2, 3, 4], [0, 2, -100, -100]])
        loss = sequence_cross_entropy(z[:, :-1], y[:, 1:])
        ref = F.cross_entropy(
            torch.cat([z[0, :3], z[1, :1]]), torch.tensor([2, 3, 4, 2])
        )
        assert_close(loss, ref)
        assert_close(torch.autograd.grad(loss, z)[0], torch.autograd.grad(ref, z)[0])

    def test_no_valid_targets(self):
        for t in (0, 3):
            z = torch.full((2, t, 4), float("nan"), requires_grad=True)
            y = torch.full((2, t), -100)
            loss = sequence_cross_entropy(z, y)
            self.assertEqual(loss.item(), 0.0)
            loss.backward()
            assert_close(z.grad, torch.zeros_like(z))

    def test_half_sum_overflow(self):
        z = torch.zeros(1, 100000, 2, dtype=torch.float16)
        y = torch.zeros(1, 100000, dtype=torch.long)
        assert_close(sequence_cross_entropy(z, y), torch.tensor(2.0).log())

    def test_population_variance_and_constant_groups(self):
        for rewards in ([2.0], [8.0, 8.0, 8.0], [1.0, 3.0, 7.0]):
            x = torch.tensor(rewards, requires_grad=True)
            y = standardize_group(x)
            assert_close(y, (x - x.mean()) / torch.sqrt(x.var(correction=0) + 1e-6))
            assert_close(y.mean(), torch.zeros(()), atol=1e-6, rtol=1e-6)
            y.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_diagnostic(self):
        with self.assertRaisesRegex(FloatingPointError, r"score.*0, 1.*inf"):
            require_finite(torch.tensor([[1.0, torch.inf]]), "score")
        with self.assertRaisesRegex(FloatingPointError, "nan"):
            require_finite(torch.tensor(torch.nan), "loss")
