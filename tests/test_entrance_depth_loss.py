import unittest

import torch

from entrance_depth import entrance_depth_loss, masked_median


class EntranceSupervisionTests(unittest.TestCase):
    def setUp(self):
        points = torch.tensor([[[[.15, .15, 1.], [.25, .15, 1.],
                                  [.70, .70, 1.], [.80, .80, 1.]]]])
        self.sensor = torch.full((1, 1, 16, 16), 8.)
        self.sensor[..., 8:, 8:] = 3.
        self.batch = {
            "keypoints": points, "obj_mask": torch.ones(1, 1),
            "depth": self.sensor, "depth_mask": torch.ones_like(self.sensor),
        }
        prediction = self.sensor.clone()
        prediction[..., 8:, 8:] = 4.
        self.prediction = prediction.requires_grad_()

    def local_loss(self, use_teacher=False):
        return entrance_depth_loss(
            self.prediction, self.batch, use_teacher=use_teacher,
            radius=4, min_pixels=10, beta=0.5,
        )

    def test_gradient_stays_in_the_labelled_patch(self):
        loss = self.local_loss()
        self.assertAlmostEqual(loss.item(), .75)
        loss.backward()
        self.assertEqual(self.prediction.grad[..., :8, :].abs().sum().item(), 0.)
        self.assertAlmostEqual(self.prediction.grad.abs().sum().item(), 1.)

    def test_canonical_condition_uses_named_points(self):
        self.batch["raw_keypoints"] = self.batch["keypoints"]
        self.batch["keypoints"] = self.batch["keypoints"][:, :, [2, 3, 0, 1]]
        self.assertAlmostEqual(self.local_loss().item(), .75)

    def test_pseudo_uses_teacher_and_respects_missing_labels(self):
        self.batch["teacher"] = torch.full_like(self.sensor, 2.)
        self.batch["has_teacher"] = torch.ones(1, 1)
        self.batch["depth_mask"].zero_()
        self.assertAlmostEqual(self.local_loss(use_teacher=True).item(), 1.75)
        self.batch["has_teacher"].zero_()
        self.assertEqual(self.local_loss(use_teacher=True).item(), 0.)

    def test_insufficient_depth_or_outside_distance_gives_finite_zero_gradient(self):
        self.batch["depth_mask"][..., 8:, :] = 0.
        self.assertEqual(self.local_loss().item(), 0.)
        self.batch["depth_mask"].fill_(1.)
        self.sensor[..., 8:, 8:] = 5.
        loss = self.local_loss()
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        self.assertTrue(torch.equal(self.prediction.grad, torch.zeros_like(self.prediction)))

    def test_even_patch_median_averages_middle_pair(self):
        values = torch.tensor([[9., 1., 4., 2., 3.]])
        mask = torch.tensor([[False, True, True, True, True]])
        self.assertEqual(masked_median(values, mask).item(), 2.5)


if __name__ == "__main__":
    unittest.main()
