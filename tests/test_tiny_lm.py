import unittest

import torch
from torch.testing import assert_close

from dlhacks.numerics import sequence_cross_entropy
from dlhacks.tiny_lm import TinyLM


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.model = TinyLM()

    def test_future_token_cannot_change_a_prefix(self):
        a, _, _ = self.model(torch.tensor([[1, 2, 3, 4]]))
        b, _, _ = self.model(torch.tensor([[1, 2, 5, 6]]))
        assert_close(a[:, :2], b[:, :2])

    def test_padding_does_not_change_routing(self):
        a, loss1, c1 = self.model(torch.tensor([[1, 2, 3]]))
        b, loss2, c2 = self.model(torch.tensor([[1, 2, 3, 0], [0, 0, 0, 0]]))
        assert_close(a, b[:1, :3])
        assert_close(b[1], torch.zeros_like(b[1]))
        assert_close(loss1, loss2)
        assert_close(c1, c2)
        self.assertEqual(c1.sum().item(), 6)

    def test_language_loss_drives_router_without_auxiliary_loss(self):
        z, _, _ = self.model(torch.tensor([[1, 2, 3, 0], [4, 5, 6, 7]]))
        loss = sequence_cross_entropy(
            z, torch.tensor([[2, 3, 4, 0], [5, 6, 7, 8]]), ignore_index=0
        )
        loss.backward()
        self.assertGreater(self.model.router.weight.grad.norm().item(), 0)
        for param in self.model.parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all())
