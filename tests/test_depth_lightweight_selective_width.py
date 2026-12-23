import unittest

import torch

from depth_lightweight_selective_width import OPTIONS, WIDTHS, unsafe_green_count
from depth_lightweight import MODELS
from export_onnx import ExportWrapper
from model import MultiTaskNet


class SelectiveWidthTests(unittest.TestCase):
    def test_unsafe_green_counts_only_false_go_decisions(self):
        self.assertEqual(unsafe_green_count({"light_cm": "[[8, 2, 1], [3, 7, 1], [4, 5, 6]]"}), 7)

    def test_only_last_two_lightweight_stages_change(self):
        self.assertEqual(tuple(OPTIONS["decoder_ch"]), WIDTHS)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            original = MultiTaskNet(pretrained=False, **MODELS["lightweight"])
            torch.manual_seed(42)
            candidate = MultiTaskNet(pretrained=False, **OPTIONS)
        left, right = original.state_dict(), candidate.state_dict()
        for name in left.keys() & right.keys():
            if name.startswith(("up3.", "up4.", "depth_head.")):
                continue
            self.assertTrue(torch.equal(left[name], right[name]), name)
        self.assertEqual(candidate.up1.low.out_channels, 256)
        self.assertEqual(candidate.up2.low.out_channels, 128)
        self.assertEqual(candidate.up3.low.out_channels, 48)
        self.assertEqual(candidate.up4.low.out_channels, 24)
        self.assertLess(sum(p.numel() for p in candidate.parameters()),
                        sum(p.numel() for p in original.parameters()))

    def test_outputs_keep_the_main_only_contract(self):
        model = MultiTaskNet(pretrained=False, **OPTIONS).eval()
        with torch.inference_mode():
            outputs = ExportWrapper(model, ("depth", "objectness", "keypoints", "light"))(
                torch.zeros(1, 3, 64, 64))
        self.assertEqual([tuple(x.shape) for x in outputs],
                         [(1, 1, 64, 64), (1, 4), (1, 4, 4, 2), (1, 3)])
        self.assertTrue(all(torch.isfinite(x).all() for x in outputs))


if __name__ == "__main__":
    unittest.main()
