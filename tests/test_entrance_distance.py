import unittest

import torch

from entrance_distance import EntranceMetrics, distance_loss, entrance_target, patch_median
from integrated_entrance import SCALAR_SETTINGS, SETTINGS
from model import MultiTaskNet


class EntranceDistanceTest(unittest.TestCase):
    def test_auxiliary_decoder_trains_but_is_excluded_from_inference(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.manual_seed(43)
        control = MultiTaskNet(pretrained=False, **SCALAR_SETTINGS["model_options"]).eval()
        torch.manual_seed(43)
        hybrid = MultiTaskNet(pretrained=False, **SETTINGS["model_options"])
        state = hybrid.inference_state_dict()
        self.assertEqual(set(state), set(control.state_dict()))
        for key, before in control.state_dict().items():
            torch.testing.assert_close(before, state[key], rtol=0, atol=0)
        image = torch.rand(2, 3, 128, 64)
        out = hybrid(image, return_aux_depth=True)
        self.assertEqual(out["aux_depth"].shape, (2, 1, 128, 64))
        out["aux_depth"].mean().backward()
        self.assertIsNotNone(hybrid.encoder.conv_stem.weight.grad)
        self.assertIsNotNone(hybrid.depth_head.weight.grad)
        self.assertIsNone(hybrid.entrance_head[-1].weight.grad)
        hybrid.eval()
        control.load_state_dict(hybrid.inference_state_dict(), strict=True)
        with torch.inference_mode():
            full = hybrid(image, return_aux_depth=True)
            stripped = control(image)
        self.assertEqual(set(full), set(stripped))
        self.assertNotIn("aux_depth", full)
        self.assertNotIn("depth", full)
        for key in full:
            torch.testing.assert_close(full[key], stripped[key], rtol=0, atol=0)
        self.assertEqual(hybrid.inference_parameter_count(), control.inference_parameter_count())

    def batch(self):
        named = torch.tensor([[[[0.4, 0.2, 1.0], [0.6, 0.2, 1.0],
                               [0.4, 0.6, 1.0], [0.6, 0.6, 1.0]]]])
        depth = torch.full((1, 1, 32, 32), 3.0)
        return dict(keypoints=named.flip(dims=(2,)), raw_keypoints=named, obj_mask=torch.ones(1, 1),
                    depth=depth, depth_mask=torch.ones_like(depth), teacher=depth + 1.0,
                    has_teacher=torch.ones(1, 1))

    def test_uses_named_start_and_excludes_missing_teacher(self):
        batch = self.batch()
        batch["depth"][:, :, :11] = 8.0
        torch.testing.assert_close(entrance_target(batch), torch.tensor([[3.0]]))
        torch.testing.assert_close(entrance_target(batch, use_teacher=True), torch.tensor([[4.0]]))
        batch["has_teacher"].zero_()
        estimate = torch.tensor([[2.0]], requires_grad=True)
        loss = distance_loss(estimate, batch, use_teacher=True)
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        torch.testing.assert_close(estimate.grad, torch.zeros_like(estimate))

    def test_masks_invalid_and_clips_edge_window(self):
        depth = torch.full((1, 1, 9, 9), 2.0)
        depth[:, :, 0, 0] = float("nan")
        center = torch.tensor([[[0.0, 0.0]]])
        torch.testing.assert_close(patch_median(depth, center, minimum=24, sensor=True), torch.tensor([[2.0]]))
        self.assertTrue(patch_median(depth, center, minimum=25, sensor=True).isnan().all())

    def test_near_range_weight_is_normalized(self):
        batch = {key: value.repeat((2,) + (1,) * (value.ndim - 1)) for key, value in self.batch().items()}
        batch["depth"][1].fill_(8.0)
        estimate = torch.tensor([[2.0], [6.0]])
        loss = distance_loss(estimate, batch, use_teacher=False, near_range=(2.0, 5.0, 2.0))
        torch.testing.assert_close(loss, torch.tensor((2 * 0.75 + 1.75) / 3))

    def test_dense_and_direct_share_target_and_metric(self):
        batch = self.batch()
        first = EntranceMetrics()
        second = EntranceMetrics()
        first.add(dict(depth=torch.full_like(batch["depth"], 3.5), keypoints_reg=batch["raw_keypoints"][..., :2]), batch)
        second.add(dict(entrance_distance=torch.tensor([[3.5]])), batch)
        self.assertEqual(first.summary(), second.summary())
        self.assertEqual(second.summary()["entrance_2-5m_MAE_m"], 0.5)
