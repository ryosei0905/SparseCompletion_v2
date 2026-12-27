"""Data-free checks for optional signal heads and online mining."""

import unittest
import torch
import torch.nn.functional as F

from model import MultiTaskNet
from experiment_loss import hard_negative_light_loss


class SignalExperimentsTest(unittest.TestCase):
    def test_optional_heads_and_gradients(self):
        for option in ("signal_hierarchical", "signal_fpn", "signal_attention"):
            with self.subTest(option=option):
                torch.manual_seed(42)
                model = MultiTaskNet(pretrained=False, predict_bbox=False,
                                     predict_height=False, **{option: True})
                result = model(torch.rand(2, 3, 64, 32))
                self.assertEqual(result["light"].shape, (2, 3))
                self.assertEqual(result["depth"].shape, (2, 1, 64, 32))
                self.assertTrue(torch.isfinite(result["light"]).all())
                if option == "signal_hierarchical":
                    torch.testing.assert_close(result["light"].exp().sum(1),
                                               torch.ones(2), atol=1e-6, rtol=1e-6)
                F.cross_entropy(result["light"], torch.tensor([0, 1])).backward()
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for n, p in model.named_parameters() if n.startswith("signal_")))

    def test_mining_preserves_normal_ce_and_targets_negatives(self):
        logits = torch.tensor([[0., 5., 0.], [0., 5., 0.], [0., 5., 0.]],
                              requires_grad=True)
        labels = torch.tensor([0, 1, 2])
        extra = hard_negative_light_loss(logits, labels, fraction=1.0, weight=0.5)
        self.assertGreater(extra.item(), 0)
        extra.backward()
        self.assertEqual(logits.grad[1].abs().sum().item(), 0)
        self.assertGreater(logits.grad[0, 1].item(), 0)
        self.assertGreater(logits.grad[2, 1].item(), 0)


if __name__ == "__main__":
    unittest.main()
