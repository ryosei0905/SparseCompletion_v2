"""Smoke checks for the isolated main-only decoder dilation experiment."""

import unittest

import torch

from model import MultiTaskNet


class DepthDilatedDecoderTest(unittest.TestCase):
    def test_dilation_changes_only_the_first_convolution_of_coarse_blocks(self):
        torch.manual_seed(42)
        control = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False)
        torch.manual_seed(42)
        dilated = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False,
                               decoder_dilation=[2, 2, 1, 1])
        self.assertEqual(control.state_dict().keys(), dilated.state_dict().keys())
        for name, original in control.state_dict().items():
            self.assertTrue(torch.equal(original, dilated.state_dict()[name]), name)
        for stage, rate in enumerate((2, 2, 1, 1), 1):
            block = getattr(dilated, f"up{stage}")
            self.assertEqual(block.conv[0].dilation, (rate, rate))
            self.assertEqual(block.conv[0].padding, (rate, rate))
            self.assertEqual(block.conv[0].stride, (1, 1))
            self.assertEqual(block.conv[3].dilation, (1, 1))
        self.assertFalse(hasattr(dilated, "bbox_head"))
        self.assertFalse(hasattr(dilated, "height_head"))

        dilated.eval()
        x = torch.randn(1, 3, 64, 64)
        out = dilated(x)
        self.assertEqual(out["depth"].shape, (1, 1, 64, 64))
        self.assertEqual(out["keypoints_reg"].shape, (1, 4, 4, 2))
        self.assertEqual(out["light"].shape, (1, 3))
        self.assertTrue(all(torch.isfinite(t).all() for t in out.values()))
        (out["depth"].mean() + out["light"].square().mean()).backward()
        self.assertIsNotNone(dilated.up1.conv[0].weight.grad)
        self.assertTrue(torch.isfinite(dilated.up1.conv[0].weight.grad).all())
        self.assertGreater(dilated.up1.conv[0].weight.grad.abs().sum().item(), 0)

    def test_invalid_rates_are_rejected(self):
        for rates in ([2, 1], [2, 0, 1, 1], [2, 1.5, 1, 1]):
            with self.subTest(rates=rates), self.assertRaises(ValueError):
                MultiTaskNet(pretrained=False, decoder_dilation=rates)


if __name__ == "__main__":
    unittest.main()
