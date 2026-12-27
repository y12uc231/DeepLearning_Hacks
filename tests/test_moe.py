"""Compare sparse dispatch against an independent dense computation on CPU."""

import unittest

import torch
from torch import nn

from dlhacks.moe import sparse_moe


def dense_reference(x, logits, experts, k):
    """Evaluate every expert, masking unwanted columns only at the end."""
    all_values = torch.stack([expert(x) for expert in experts], dim=1)
    chosen = logits.argsort(dim=1, descending=True)[:, :k]
    mask = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, chosen, True)
    gates = logits.softmax(dim=1) * mask
    if k > 1:
        gates = gates / gates.sum(dim=1, keepdim=True)
    return (all_values * gates.unsqueeze(-1)).sum(dim=1)


class TestSparseMoE(unittest.TestCase):
    def test_worked_example_and_skipped_expert(self):
        class Unused(nn.Module):
            def forward(self, x):
                raise AssertionError("an idle expert ran")

        experts = [nn.Linear(1, 1, bias=False) for _ in range(3)]
        with torch.no_grad():
            for expert, scale in zip(experts, [1.0, 2.0, 3.0]):
                expert.weight.fill_(scale)
        x = torch.tensor([[2.0], [4.0]])
        logits = torch.tensor([[6.0, 2.0, 1.0, 1.0], [1.0, 3.0, 5.0, 1.0]]).log()
        result = sparse_moe(x, logits, [*experts, Unused()], k=2)
        self.assertEqual(result.expert_indices.tolist(), [[0, 1], [2, 1]])
        self.assertEqual(result.counts.tolist(), [1, 2, 1, 0])
        torch.testing.assert_close(
            result.weights, torch.tensor([[0.75, 0.25], [0.625, 0.375]])
        )
        torch.testing.assert_close(result.output, torch.tensor([[2.5], [10.5]]))
        # 4 * dot([.25, .5, .25, 0], [.35, .25, .30, .10])
        torch.testing.assert_close(result.balance_loss, torch.tensor(1.15))

    def test_dense_reference_forward_and_backward(self):
        # Every expert wins at least once, so all parameter gradients exist.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            experts = nn.ModuleList(
                nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 2))
                for _ in range(3)
            ).double()
            x = torch.randn(3, 2, dtype=torch.double, requires_grad=True)
        logits = torch.tensor(
            [[3.0, 1.0, 0.0], [0.0, 4.0, 1.0], [1.0, 0.0, 2.0]],
            dtype=torch.double,
            requires_grad=True,
        )
        variables = (x, logits, *experts.parameters())
        for k in (1, 2, 3):
            with self.subTest(k=k):
                actual = sparse_moe(x, logits, experts, k).output
                expected = dense_reference(x, logits, experts, k)
                torch.testing.assert_close(actual, expected)
                actual_grads = torch.autograd.grad(actual.square().sum(), variables)
                expected_grads = torch.autograd.grad(expected.square().sum(), variables)
                for grad, reference in zip(actual_grads, expected_grads):
                    torch.testing.assert_close(grad, reference, rtol=1e-9, atol=1e-10)

    def test_top_one_preserves_task_gradient(self):
        x = torch.tensor([[4.0]])
        logits = torch.tensor([[3.0, 1.0]]).log().requires_grad_()
        result = sparse_moe(x, logits, [nn.Identity(), nn.Identity()], k=1)
        torch.testing.assert_close(result.output, torch.tensor([[3.0]]))
        result.output.sum().backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[0.75, -0.75]]))

    def test_gradcheck_away_from_routing_boundaries(self):
        x = torch.tensor([[-1.0, 2.0]], dtype=torch.double, requires_grad=True)
        logits = torch.tensor(
            [[0.4, 1.2, -0.7]], dtype=torch.double, requires_grad=True
        )
        experts = [nn.Identity(), nn.ReLU(), nn.Tanh()]

        def forward(tokens, scores):
            r = sparse_moe(tokens, scores, experts, k=2)
            return r.output, r.balance_loss

        self.assertTrue(torch.autograd.gradcheck(forward, (x, logits)))

    def test_low_precision_and_extreme_logits(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.tensor([[3.0, -4.0]], dtype=dtype)
                logits = torch.tensor([[1_000.0, 999.0, -1_000.0]], dtype=dtype)
                result = sparse_moe(x, logits, [nn.Identity() for _ in range(3)])
                self.assertEqual(result.weights.dtype, torch.float32)
                self.assertEqual(result.balance_loss.dtype, torch.float32)
                torch.testing.assert_close(
                    result.weights, logits.float()[:, :2].softmax(-1)
                )
                torch.testing.assert_close(result.output, x)

    def test_balanced_counts(self):
        x = torch.ones(3, 1)
        result = sparse_moe(x, torch.eye(3), [nn.Identity() for _ in range(3)], k=1)
        self.assertEqual(result.counts.tolist(), [1, 1, 1])
        torch.testing.assert_close(result.balance_loss, torch.tensor(1.0))

    def test_invalid_arguments(self):
        x, logits = torch.ones(2, 3), torch.ones(2, 2)
        experts = [nn.Identity(), nn.Identity()]
        for k in (0, 3, True, 1.0):
            with self.subTest(k=k), self.assertRaises(ValueError):
                sparse_moe(x, logits, experts, k)
        for tokens, scores in [
            (x[0], logits),
            (x, logits[:1]),
            (x[:0], logits[:0]),
            (x, logits[:, :1]),
            (x, logits * float("nan")),
        ]:
            with self.assertRaises(ValueError):
                sparse_moe(tokens, scores, experts)
        with self.assertRaises(TypeError):
            sparse_moe(x.long(), logits, experts)
        with self.assertRaisesRegex(ValueError, "preserve shape"):
            sparse_moe(x, logits, [nn.Linear(3, 1), nn.Identity()])


if __name__ == "__main__":
    unittest.main()
