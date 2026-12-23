"""Check that only the coarse decoder blocks change in the hybrid model."""

import unittest

import torch

from depth_lightweight_hybrid import OPTIONS
from depth_near_range import MODEL_OPTIONS
from model import LightweightUpBlock, MultiTaskNet, UpBlock


class HybridDecoderTests(unittest.TestCase):
    def test_blocks_initialization_and_outputs(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            control = MultiTaskNet(pretrained=False, **MODEL_OPTIONS)
            control_state = control.state_dict()
            torch.manual_seed(42)
            hybrid = MultiTaskNet(pretrained=False, **OPTIONS)
            hybrid_state = hybrid.state_dict()

        self.assertIsInstance(hybrid.up1, LightweightUpBlock)
        self.assertIsInstance(hybrid.up2, LightweightUpBlock)
        self.assertIsInstance(hybrid.up3, UpBlock)
        self.assertIsInstance(hybrid.up4, UpBlock)
        for name in control_state.keys() & hybrid_state.keys():
            if not name.startswith(("up1.", "up2.")):
                self.assertTrue(torch.equal(control_state[name], hybrid_state[name]), name)

        self.assertLess(sum(p.numel() for p in hybrid.parameters()),
                        sum(p.numel() for p in control.parameters()))
        hybrid.eval()
        x = torch.randn(1, 3, 64, 64)
        out = hybrid(x)
        self.assertEqual(out["depth"].shape, (1, 1, 64, 64))
        self.assertEqual(out["keypoints_reg"].shape, (1, 4, 4, 2))
        self.assertEqual(out["light"].shape, (1, 3))
        self.assertFalse(hasattr(hybrid, "bbox_head"))
        self.assertFalse(hasattr(hybrid, "height_head"))
        self.assertTrue(all(torch.isfinite(value).all() for value in out.values()))
        out["depth"].mean().backward()
        self.assertGreater(hybrid.up1.refine[0].weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
