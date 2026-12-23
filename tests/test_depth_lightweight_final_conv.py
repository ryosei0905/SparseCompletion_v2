"""Check the isolated high-resolution convolution replacement."""

import unittest

import torch
from torch import nn

from model import MultiTaskNet


class FinalConvTests(unittest.TestCase):
    def test_only_up4_second_convolution_changes(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            control = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False)
            torch.manual_seed(42)
            candidate = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False,
                                     separable_last=True)
        original = control.state_dict()
        changed = candidate.state_dict()
        for name in original.keys() & changed.keys():
            if not name.startswith("up4.conv.3."):
                self.assertTrue(torch.equal(original[name], changed[name]), name)
        self.assertIsInstance(candidate.up4.conv[3], nn.Sequential)
        self.assertEqual(candidate.up4.conv[3][0].groups, 32)
        self.assertEqual(candidate.up4.conv[3][1].kernel_size, (1, 1))
        self.assertLess(sum(p.numel() for p in candidate.parameters()),
                        sum(p.numel() for p in control.parameters()))
        candidate.eval()
        out = candidate(torch.randn(1, 3, 64, 64))
        self.assertEqual(out["depth"].shape, (1, 1, 64, 64))
        self.assertEqual(out["light"].shape, (1, 3))
        self.assertTrue(all(torch.isfinite(value).all() for value in out.values()))
        out["depth"].mean().backward()
        self.assertGreater(candidate.up4.conv[3][0].weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()

