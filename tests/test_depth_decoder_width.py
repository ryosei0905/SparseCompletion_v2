"""Check the isolated four-stage decoder-width comparison."""

import unittest
import subprocess
from pathlib import Path
from types import ModuleType

import torch

from model import MultiTaskNet
from depth_decoder_width import CONTROL_REVISION


OPTIONS = {"pretrained": False, "predict_bbox": False, "predict_height": False}
DEPTH_PREFIXES = ("up1.", "up2.", "up3.", "up4.", "depth_head.")


class DecoderWidthTest(unittest.TestCase):
    def test_default_matches_saved_main_only_model(self):
        source = subprocess.check_output(
            ["git", "show", f"{CONTROL_REVISION}:model.py"], cwd=Path(__file__).resolve().parents[1])
        archived_module = ModuleType("archived_main_only_model")
        exec(compile(source, "archived/model.py", "exec"), archived_module.__dict__)
        torch.manual_seed(42)
        archived = archived_module.MultiTaskNet(**OPTIONS)
        torch.manual_seed(42)
        current = MultiTaskNet(**OPTIONS)
        self.assertEqual(archived.state_dict().keys(), current.state_dict().keys())
        for name, original in archived.state_dict().items():
            self.assertTrue(torch.equal(original, current.state_dict()[name]), name)

    def test_only_depth_branch_changes_and_shared_initialization_matches(self):
        torch.manual_seed(42)
        control = MultiTaskNet(**OPTIONS)
        control_rng = torch.get_rng_state().clone()
        torch.manual_seed(42)
        width75 = MultiTaskNet(**OPTIONS, decoder_ch=(192, 96, 48, 24))
        self.assertTrue(torch.equal(control_rng, torch.get_rng_state()))
        for name, original in control.state_dict().items():
            if not name.startswith(DEPTH_PREFIXES):
                self.assertTrue(torch.equal(original, width75.state_dict()[name]), name)
        self.assertFalse(hasattr(width75, "bbox_head"))
        self.assertFalse(hasattr(width75, "height_head"))
        self.assertEqual([getattr(width75, f"up{i}").conv[0].out_channels
                          for i in range(1, 5)], [192, 96, 48, 24])

        torch.manual_seed(42)
        width50 = MultiTaskNet(**OPTIONS, decoder_ch=(128, 64, 32, 16))
        sizes = [sum(p.numel() for p in m.parameters()) for m in (control, width75, width50)]
        self.assertGreater(sizes[0], sizes[1])
        self.assertGreater(sizes[1], sizes[2])

        width75.eval()
        out = width75(torch.randn(1, 3, 64, 64))
        self.assertEqual(out["depth"].shape, (1, 1, 64, 64))
        self.assertEqual(out["keypoints_reg"].shape, (1, 4, 4, 2))
        self.assertEqual(out["light"].shape, (1, 3))
        self.assertTrue(all(torch.isfinite(t).all() for t in out.values()))
        (out["depth"].mean() + out["light"].square().mean()).backward()
        self.assertGreater(width75.up4.conv[0].weight.grad.abs().sum().item(), 0)
        self.assertGreater(width75.light_head.weight.grad.abs().sum().item(), 0)

    def test_invalid_channel_widths_are_rejected(self):
        for widths in ((192, 96), (192, 96, 48, 0), (192, 96, 48, 25)):
            with self.subTest(widths=widths), self.assertRaises(ValueError):
                MultiTaskNet(**OPTIONS, decoder_ch=widths)


if __name__ == "__main__":
    unittest.main()
