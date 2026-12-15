import unittest

import torch

from integrated_mobile import PROFILES
from integration_grid import rank_configurations
from model import MultiTaskNet


class IntegratedMobileTest(unittest.TestCase):
    def test_factorial_changes_are_limited_to_architecture(self):
        control = rank_configurations("task", (1,))[0]
        self.assertEqual(PROFILES["baseline"], control)
        expected = {
            "baseline": ("efficientnet_b0", "standard"),
            "encoder": ("mobileone_s0", "standard"),
            "decoder": ("efficientnet_b0", "lightweight"),
            "encoder-decoder": ("mobileone_s0", "lightweight"),
        }
        for name, configuration in PROFILES.items():
            with self.subTest(name=name):
                encoder, decoder = expected[name]
                self.assertEqual(configuration.record(), {**control.record(), "encoder": encoder, "decoder": decoder})

    def test_output_contract_and_decoder_parameter_reduction(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        parameters = {}
        expected_shapes = None
        image = torch.zeros(1, 3, 512, 256)
        for name, configuration in PROFILES.items():
            with self.subTest(name=name):
                settings = configuration.settings()
                model = MultiTaskNet(pretrained=False, encoder_name=settings["encoder_name"],
                                     **settings["model_options"]).eval()
                with torch.inference_mode():
                    outputs = model(image, use_geometry=False)
                shapes = {key: tuple(value.shape) for key, value in outputs.items()}
                if expected_shapes is None:
                    self.assertEqual(shapes["depth"], (1, 1, 512, 256))
                    self.assertEqual(shapes["light"], (1, 3))
                    self.assertTrue({"angle_vector", "keypoints_reg", "bbox"} <= shapes.keys())
                    expected_shapes = shapes
                self.assertEqual(shapes, expected_shapes)
                self.assertTrue(all(torch.isfinite(value).all() for value in outputs.values()))
                parameters[name] = sum(param.numel() for param in model.parameters())
        self.assertLess(parameters["decoder"], parameters["baseline"])
        self.assertLess(parameters["encoder-decoder"], parameters["encoder"])


if __name__ == "__main__":
    unittest.main()
