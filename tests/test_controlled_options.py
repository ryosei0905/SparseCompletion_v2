"""Small data-free checks for the optional comparison components."""

import unittest

import torch

from experiment_loss import (entrance_weighted_keypoint_loss,
                             predicted_entrance_depth_loss, unsafe_green_penalty)
from model import MultiTaskNet


class ControlledOptionsTest(unittest.TestCase):
    def test_false_green_penalty_targets_unsafe_classes(self):
        logits = torch.tensor([[0., 2., 0.], [0., 2., 0.], [0., 2., 0.]], requires_grad=True)
        labels = torch.tensor([0, 1, 2])
        loss = unsafe_green_penalty(logits, labels, 0.5)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertGreater(logits.grad[0, 1].item(), 0)
        self.assertEqual(logits.grad[1, 1].item(), 0)
        self.assertGreater(logits.grad[2, 1].item(), 0)

    def test_near_point_weight_preserves_baseline_at_one(self):
        pred = torch.zeros(1, 1, 4, 2)
        truth = torch.ones(1, 1, 4, 3)
        expected = (pred - truth[..., :2]).abs().sum() / 4 / 2
        self.assertAlmostEqual(entrance_weighted_keypoint_loss(pred, truth, 1).item(),
                               expected.item())

    def test_entrance_loss_backpropagates_to_depth_and_points(self):
        depth = torch.full((1, 1, 16, 16), 2., requires_grad=True)
        points = torch.tensor([[[[0., 0.], [0., 0.], [.4, .5], [.6, .5]]]],
                              requires_grad=True)
        truth = torch.cat([points.detach(), torch.ones(1, 1, 4, 1)], dim=-1)
        sensor = torch.full((1, 1, 16, 16), 3.)
        mask = torch.ones_like(sensor)
        loss = predicted_entrance_depth_loss(depth, points, truth, sensor, mask)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertGreater(depth.grad.abs().sum().item(), 0)

    def test_optional_architectures_shapes(self):
        sample = torch.rand(1, 3, 64, 32)
        for options in ({}, {"signal_multiscale": True}, {"full_resolution_depth": True}):
            model = MultiTaskNet(pretrained=False, predict_bbox=False,
                                 predict_height=False, **options).eval()
            with torch.no_grad():
                result = model(sample)
            self.assertEqual(result["depth"].shape, (1, 1, 64, 32))
            self.assertEqual(result["light"].shape, (1, 3))
            self.assertEqual(result["keypoints_reg"].shape, (1, 4, 4, 2))

    def test_five_stage_retains_other_head_initialization(self):
        torch.manual_seed(42)
        baseline = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False)
        torch.manual_seed(42)
        five_stage = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False,
                                  full_resolution_depth=True)
        for name in ("up1.reduce.weight", "head_feat.0.weight", "obj_head.weight",
                     "kpt_head.weight", "light_head.weight"):
            self.assertTrue(torch.equal(baseline.state_dict()[name], five_stage.state_dict()[name]),
                            name)


if __name__ == "__main__":
    unittest.main()
