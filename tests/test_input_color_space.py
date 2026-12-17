import colorsys
import unittest

import torch

from color_space import input_transform, rgb_to_hsv
from entrance_evaluation import EntranceDepthMetrics


class InputColorTests(unittest.TestCase):
    def test_hsv_matches_reference_for_achromatic_and_colored_pixels(self):
        pixels = [(0., 0., 0.), (0.5, 0.5, 0.5), (1., 0., 0.), (0., 1., 0.),
                  (0., 0., 1.), (1., 0., 1.), (1., 0.5, 0.), (0.1, 0.6, 0.8), (1., 0., 0.01)]
        rgb = torch.tensor(pixels).T[:, None, :]
        expected = torch.tensor([colorsys.rgb_to_hsv(*pixel) for pixel in pixels]).T[:, None, :]
        torch.testing.assert_close(rgb_to_hsv(rgb), expected)
        torch.testing.assert_close(rgb_to_hsv(rgb.unsqueeze(0)), expected.unsqueeze(0))

    def test_transform_changes_only_image(self):
        sample = {"image": torch.tensor([0., 1., 0.]).view(3, 1, 1), "depth": torch.ones(1, 1, 1),
                  "depth_mask": torch.ones(1, 1, 1), "light": torch.tensor(1)}
        self.assertIsNone(input_transform("rgb"))
        hsv = input_transform("hsv")(sample)
        self.assertIs(sample["depth"], hsv["depth"])
        self.assertIs(sample["depth_mask"], hsv["depth_mask"])
        self.assertIs(sample["light"], hsv["light"])
        torch.testing.assert_close(hsv["image"].flatten(), torch.tensor([1/3, 1., 1.]))
        torch.testing.assert_close(sample["image"].flatten(), torch.tensor([0., 1., 0.]))

    def test_entrance_metric_reads_the_annotated_near_edge(self):
        metric = EntranceDepthMetrics()
        sensor = torch.full((1, 1, 20, 20), 9.)
        sensor[..., 11:, 6:15] = 3.
        sensor[..., 15, 10] = 1.
        mask = torch.ones_like(sensor)
        mask[..., 15, 10] = 0.
        predicted = torch.full_like(sensor, 4.)
        points = torch.tensor([[[[0.4, 0.15, 1.], [0.6, 0.15, 1.],
                                 [0.4, 0.75, 1.], [0.6, 0.75, 1.]]]])
        metric.add(points, predicted, sensor, mask, torch.ones(1, 1, dtype=torch.bool))
        report = metric.summary()
        self.assertEqual(report["entrance_2-5m_count"], 1)
        self.assertEqual(report["entrance_2-5m_gt_position_count"], 1)
        self.assertEqual(report["entrance_2-5m_gt_position_mae_m"], 1.)


if __name__ == "__main__":
    unittest.main()
