import math
import unittest

import numpy as np
import torch

from entrance_depth import EntranceDepthMetrics, patch_median
from loss import SoftDeltaLoss
from train_teacher_only import depth_loss_teacher_only


class NearRangeLossTests(unittest.TestCase):
    def test_uniform_weight_matches_soft_delta_value_and_gradient(self):
        target = torch.tensor([2., 3., 5., 8.])
        prediction = torch.tensor([2.4, 3.2, 6.7, 8.8], requires_grad=True)
        original = SoftDeltaLoss()(prediction, target, interpolate=False)
        for setting in ((2., 5., 1.), (2., 9., 2.), (9., 10., 2.)):
            weighted = SoftDeltaLoss(near_range=setting)(prediction, target, interpolate=False)
            torch.testing.assert_close(weighted, original)
            original_grad, = torch.autograd.grad(original, prediction, retain_graph=True)
            weighted_grad, = torch.autograd.grad(weighted, prediction)
            torch.testing.assert_close(weighted_grad, original_grad)

    def test_distance_bounds_and_mask_apply_to_every_term(self):
        target = torch.tensor([1., 2., 4., 5., 9.])
        prediction = target * torch.exp(torch.tensor([0.1, 0.2, 0.4, 0.8, 9.0]))
        obs = SoftDeltaLoss(near_range=(2., 5., 2.))(
            prediction, target, mask=torch.tensor([True, True, True, True, False]),
            interpolate=False,
        )
        errors = [0.1, 0.2, 0.4, 0.8]
        weights = [1, 2, 2, 1]
        total = sum(weights)
        average = sum(w * e for w, e in zip(weights, errors)) / total
        variance = (sum(w * (e - average) ** 2 for w, e in zip(weights, errors))
                    / (total - sum(w ** 2 for w in weights) / total))
        bound = 0.2 * max(errors)
        berhu = sum(w * (e if e <= bound else (e ** 2 + bound ** 2) / (2 * bound))
                    for w, e in zip(weights, errors)) / total
        hinge = sum(w * max(e - math.log(1.25), 0) for w, e in zip(weights, errors)) / total
        self.assertAlmostEqual(float(obs), 10 * (math.sqrt(variance + 0.15 * berhu) + hinge), places=5)

    def test_zero_error_and_sparse_masks_have_finite_gradients(self):
        target = torch.tensor([2., 5.])
        criterion = SoftDeltaLoss(near_range=(2., 5., 2.))
        for mask in (None, torch.tensor([False, True]), torch.tensor([False, False])):
            pred = target.clone().requires_grad_()
            value = criterion(pred, target, mask=mask, interpolate=False)
            value.backward()
            self.assertTrue(torch.isfinite(value).item())
            self.assertTrue(torch.isfinite(pred.grad).all().item())

    def test_pseudo_weight_uses_the_teacher_and_ignores_missing_labels(self):
        prediction = torch.tensor([[2.5, 4.5, 6.0], [4.0, 4.0, 4.0]], requires_grad=True)
        teacher = torch.tensor([[1.5, 3.0, 6.5], [0.0, 0.0, 0.0]])
        batch = {"teacher": teacher, "depth": torch.full_like(teacher, 3.0),
                 "has_teacher": torch.tensor([[1.0], [0.0]])}
        criterion = SoftDeltaLoss(near_range=(2., 5., 2.))
        value, _, _ = depth_loss_teacher_only(criterion, prediction, batch)
        expected = criterion(prediction[:1], teacher[:1], interpolate=False)
        torch.testing.assert_close(value, expected)
        value.backward()
        torch.testing.assert_close(prediction.grad[1], torch.zeros(3))


class EntranceDepthTests(unittest.TestCase):
    def test_patch_clips_at_edge_and_respects_sensor_mask(self):
        sensor = np.array([[2., 4., 17.], [0., 3., 17.], [np.nan, 99., 17.]])
        mask = sensor != 3.
        self.assertEqual(patch_median(sensor, (0., 0.), mask, radius=1), 3.)
        self.assertIsNone(patch_median(sensor, (3., 0.)))

    def test_gt_and_predicted_positions_use_the_same_sensor_reference(self):
        sensor = torch.full((1, 1, 32, 32), 3.)
        model_depth = torch.full_like(sensor, 5.)
        model_depth[:, :, :, :16] = 4.
        gt = torch.tensor([[[[.1, .1], [.9, .1], [.2, .6], [.3, .6]]]])
        pred = gt.clone()
        pred[..., 2:, 0] += .5
        stat = EntranceDepthMetrics()
        stat.add(pred, gt, model_depth, sensor, torch.ones_like(sensor), torch.tensor([[True]]))
        # A clipped missing reading must not be counted as a sensor reference.
        stat.add(pred, gt, model_depth, torch.full_like(sensor, .001), torch.ones_like(sensor),
                 torch.tensor([[True]]))
        info = stat.summary()
        self.assertEqual(info["entrance_sensor_count"], 1)
        self.assertEqual(info["entrance_2-5m_count"], 1)
        self.assertEqual(info["entrance_2-5m_gt_position_mae_m"], 1.)
        self.assertEqual(info["entrance_2-5m_predicted_position_mae_m"], 2.)

    def test_canonical_order_is_reversed_using_the_named_labels(self):
        sensor = torch.full((1, 1, 32, 32), 3.)
        model_depth = torch.full_like(sensor, 5.)
        model_depth[:, :, :, :16] = 4.
        gt = torch.tensor([[[[.8, .7], [.9, .7], [.2, .6], [.3, .6]]]])
        canonical_order = torch.tensor([2, 3, 1, 0])
        stat = EntranceDepthMetrics()
        stat.add(gt[:, :, canonical_order], gt, model_depth, sensor, torch.ones_like(sensor),
                 torch.tensor([[True]]), raw_order=canonical_order.argsort()[None, None])
        self.assertEqual(stat.summary()["entrance_2-5m_predicted_position_mae_m"], 1.)


if __name__ == "__main__":
    unittest.main()
