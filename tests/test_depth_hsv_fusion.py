import colorsys
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from depth_hsv_fusion import ENTRANCE_COUNTS, METRICS, write_comparison
from entrance_evaluation import EntranceDepthMetrics
from final_baseline import read_json, read_rows
from model import MultiTaskNet, saturation_and_value


class DepthSVFusionTests(unittest.TestCase):
    def test_saturation_and_value_include_black_and_gray(self):
        rgb = torch.tensor([[[[0., .5, .8]], [[0., .5, .4]], [[0., .5, .2]]]])
        expected = torch.tensor([[[[0., 0., .75]], [[0., .5, .8]]]])
        torch.testing.assert_close(saturation_and_value(rgb), expected)

    def test_circular_hue_matches_reference_and_wraps_at_red(self):
        pixels = [(0, 0, 0), (.4, .4, .4), (1, .02, 0), (1, 0, .02),
                  (0, 1, 0), (0, 0, 1), (.2, .3, .8)]
        rgb = torch.tensor(pixels).T[None, :, None, :]
        expected = []
        for pixel in pixels:
            h, s, v = colorsys.rgb_to_hsv(*pixel)
            expected.append((s, v, s * math.cos(math.tau * h), s * math.sin(math.tau * h)))
        actual = saturation_and_value(rgb, include_hue=True)
        torch.testing.assert_close(actual, torch.tensor(expected).T[None, :, None, :])
        self.assertLess((actual[:, 2:, :, 2] - actual[:, 2:, :, 3]).norm().item(), .05)

    def test_hue_branch_starts_from_the_same_rgb_predictions(self):
        options = {"pretrained": False, "predict_bbox": False, "predict_height": False}
        torch.manual_seed(43)
        sv = MultiTaskNet(**options, depth_sv_fusion=True).eval()
        torch.manual_seed(43)
        svh = MultiTaskNet(**options, depth_hue_fusion=True).eval()
        self.assertEqual(svh.depth_sv_weight.numel(), 128)
        image = torch.rand(1, 3, 64, 32)
        with torch.no_grad():
            for key, value in sv(image).items():
                torch.testing.assert_close(svh(image)[key], value, rtol=0, atol=0)
        svh(image)["depth"].mean().backward()
        self.assertGreater(svh.depth_sv_weight.grad[:, 2:].abs().sum().item(), 0.)

    def test_entrance_reads_both_locations_against_the_same_sensor_target(self):
        sensor = torch.full((1, 1, 32, 32), 3.)
        depth = torch.full_like(sensor, 3.)
        depth[..., 15:, :] = 5.
        gt = torch.tensor([[[[.25, .6, 1.], [.75, .6, 1.], [.25, .25, 1.], [.75, .25, 1.]]]])
        canonical = torch.tensor([[[[.25, .7], [.75, .7], [.25, .8], [.75, .8]]]])
        metric = EntranceDepthMetrics()
        metric.add(canonical, gt, depth, sensor, torch.ones_like(sensor), torch.tensor([[True]]),
                   raw_order=torch.tensor([[[2, 3, 0, 1]]]))
        result = metric.summary()
        self.assertEqual(result["entrance_2-5m_count"], 1)
        self.assertEqual(result["entrance_2-5m_predicted_position_count"], 1)
        self.assertEqual(result["entrance_2-5m_gt_position_mae_m"], 0.)
        self.assertEqual(result["entrance_2-5m_predicted_position_mae_m"], 2.)

    def test_report_with_both_controls(self):
        def records(value):
            return [dict.fromkeys(METRICS, value) | dict.fromkeys(ENTRANCE_COUNTS, 1)
                    | {"seed": seed, "selected_epoch": 10} for seed in (42, 43, 44)]

        with TemporaryDirectory() as sandbox:
            output = Path(sandbox)
            results = {"rgb": records(3.), "rgb_sv": records(2.), "rgb_svh": records(1.)}
            write_comparison(output, "gt/raw", results, "reference", {"rgb": "r", "rgb_sv": "sv"})
            report = read_json(output / "comparison.json")
            key = "entrance_2-5m_predicted_position_mae_m"
            self.assertEqual(report["metrics"][key]["paired_delta_vs"],
                             {"rgb": {"mean": -2., "sd": 0.}, "rgb_sv": {"mean": -1., "sd": 0.}})
            rows = read_rows(output / "comparison.csv")
            self.assertEqual([row["seed"] for row in rows], ["42", "43", "44"])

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
