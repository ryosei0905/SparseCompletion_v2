import unittest

import torch

from depth_lightweight import MODELS
from export_onnx import ExportWrapper
from model import MultiTaskNet


class MatchedDecoderTests(unittest.TestCase):
    def test_shared_initialization_and_rng_match_the_standard_model(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            standard = MultiTaskNet(pretrained=False, **MODELS["standard"]).state_dict()
            rng_standard = torch.get_rng_state()
            torch.manual_seed(42)
            light = MultiTaskNet(pretrained=False, **MODELS["lightweight"]).state_dict()
            shared = {name for name in standard if not name.startswith(("up1.", "up2.", "up3.", "up4."))}
            self.assertEqual(shared, {name for name in light if not name.startswith(("up1.", "up2.", "up3.", "up4."))})
            for name in shared:
                self.assertTrue(torch.equal(standard[name], light[name]), name)
            self.assertTrue(torch.equal(rng_standard, torch.get_rng_state()))

    def test_lightweight_decoder_reduces_size_with_the_same_output_shapes(self):
        outputs = ("depth", "objectness", "keypoints", "light")
        image = torch.zeros(1, 3, 64, 64)
        sizes = {}
        with torch.inference_mode():
            for name, options in MODELS.items():
                net = MultiTaskNet(pretrained=False, **options).eval()
                sizes[name] = sum(p.numel() for p in net.parameters())
                result = ExportWrapper(net, outputs)(image)
                self.assertEqual([tuple(v.shape) for v in result],
                                 [(1, 1, 64, 64), (1, 4), (1, 4, 4, 2), (1, 3)])
                self.assertTrue(all(torch.isfinite(v).all() for v in result))
        self.assertLess(sizes["lightweight"], sizes["standard"])


if __name__ == "__main__":
    unittest.main()
