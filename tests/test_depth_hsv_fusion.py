import unittest

import torch

from model import MultiTaskNet, saturation_and_value


class DepthSVFusionTests(unittest.TestCase):
    def test_saturation_and_value_include_black_and_gray(self):
        rgb = torch.tensor([[[[0., .5, .8]], [[0., .5, .4]], [[0., .5, .2]]]])
        expected = torch.tensor([[[[0., 0., .75]], [[0., .5, .8]]]])
        torch.testing.assert_close(saturation_and_value(rgb), expected)

    def test_identical_initial_model_and_depth_only_residual(self):
        options = {"pretrained": False, "predict_bbox": False, "predict_height": False}
        torch.manual_seed(42)
        control = MultiTaskNet(**options).eval()
        control_rng = torch.get_rng_state()
        torch.manual_seed(42)
        fusion = MultiTaskNet(**options, depth_sv_fusion=True).eval()
        self.assertTrue(torch.equal(torch.get_rng_state(), control_rng))

        control_state = control.state_dict()
        fusion_state = fusion.state_dict()
        self.assertEqual(fusion_state.keys() - control_state.keys(), {"depth_sv_weight"})
        self.assertEqual(fusion.depth_sv_weight.numel(), 64)
        for name, tensor in control_state.items():
            torch.testing.assert_close(fusion_state[name], tensor, rtol=0, atol=0)

        image = torch.rand(1, 3, 64, 32)
        with torch.no_grad():
            before, initialized = control(image), fusion(image)
            self.assertEqual(before.keys(), initialized.keys())
            for name, tensor in before.items():
                torch.testing.assert_close(initialized[name], tensor, rtol=0, atol=0)

        fusion(image)["depth"].mean().backward()
        gradient = fusion.depth_sv_weight.grad
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0.)
        with torch.no_grad():
            fusion.depth_sv_weight.add_(gradient, alpha=-0.1)
            changed = fusion(image)
            self.assertFalse(torch.equal(before["depth"], changed["depth"]))
            for name in ("light", "keypoints_reg", "objectness"):
                torch.testing.assert_close(changed[name], before[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
