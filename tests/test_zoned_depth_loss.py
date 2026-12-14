import math
import unittest

import torch

from zoned_depth_loss import zoned_rmse_for_batch, zoned_rmse_loss


def smooth(error):
    return math.sqrt(error * error + 1e-6) - 0.001


class ZonedDepthLossTest(unittest.TestCase):
    def test_each_occupied_band_and_each_image_has_equal_weight(self):
        target = torch.tensor([[[[1.0, 2.0, 5.0, 10.0, 20.0, 0.0, float("nan")]]],
                               [[[2.0, 3.0, 4.0, 2.0, 20.0, 0.0, float("inf")]]]])
        predicted = torch.tensor([[[[2.0, 3.0, 7.0, 13.0, 50.0, 30.0, 30.0]]],
                                  [[[6.0, 7.0, 8.0, 55.0, 50.0, 30.0, 30.0]]]], requires_grad=True)
        mask = torch.ones_like(target)
        mask[1, 0, 0, 3] = 0
        loss = zoned_rmse_loss(predicted, target, mask)
        expected = ((smooth(1) + smooth(2) + smooth(3)) / 3 + smooth(4)) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(predicted.grad).all())
        self.assertEqual(torch.count_nonzero(predicted.grad[..., 4:]).item(), 0)
        self.assertEqual(predicted.grad[1, 0, 0, 3].item(), 0)

    def test_pseudo_uses_only_images_with_pseudo_depth_and_ignores_sensor_mask(self):
        predicted = torch.tensor([3.0, 12.0]).reshape(2, 1, 1, 1).requires_grad_()
        batch = dict(
            teacher=torch.tensor([2.0, 1.0]).reshape_as(predicted),
            has_teacher=torch.tensor([[1.0], [0.0]]),
            depth=torch.full_like(predicted, 10.0),
            depth_mask=torch.zeros_like(predicted),
        )
        loss = zoned_rmse_for_batch(predicted, batch, use_teacher=True)
        self.assertAlmostEqual(loss.item(), smooth(1), places=6)
        loss.backward()
        self.assertEqual(predicted.grad[1].item(), 0)
        self.assertGreater(predicted.grad[0].item(), 0)

    def test_no_reliable_values_returns_differentiable_zero(self):
        predicted = torch.full((2, 1, 1, 2), 2.0, requires_grad=True)
        truth = torch.zeros_like(predicted)
        loss = zoned_rmse_loss(predicted, truth, torch.ones_like(predicted))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertEqual(torch.count_nonzero(predicted.grad).item(), 0)


if __name__ == "__main__":
    unittest.main()
