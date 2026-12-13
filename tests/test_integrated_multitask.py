import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import final_baseline as baseline
import integrated_multitask as study
import integrated_multitask_v2 as study_v2
from integrated_multitask_v3 import V3
from dataset import IMG_SIZE, LIGHT_MAP
from evaluate_v3 import direct_angle_errors, evaluate_ckpt, summarize_direct_angle
from integration_grid import Configuration, combinations, rank_configurations
from model import MultiTaskNet
from signal_calibration import PRECISION, RECALL, score_signals, select_threshold
from signal_imvisible import EXTERNAL_PER_CLASS, ExternalSignalTraining, SignalBatchSampler, SignalImages
from train_v3 import train


class IntegratedMultitaskTests(unittest.TestCase):
    def test_standard_stage_reuses_completed_geometry_depth_for_the_comparison(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            control, geometry, standard = (root / name for name in ("baseline", "geometry-depth", "integrated-standard"))
            for folder in (control, geometry, standard):
                folder.mkdir()
                baseline.write_json(folder / "selection_lock.json", {"imported_reference_lock_sha256": "reference"})
            baseline.write_json(geometry / "test_summary.json", {})
            (control / "test_results.csv").touch()
            with (
                patch.object(study, "control_rows_with_diagnostics", return_value=[]),
                patch.object(study, "control_precision", return_value=0.9),
                patch.object(study, "ExternalSignalTraining") as external,
                patch.object(study, "evaluate_external"),
                patch.object(study, "evaluate_calibration") as calibrate,
                patch.object(study, "write_paired_comparison") as compare,
                patch.object(baseline, "prepare_run", side_effect=lambda folder, *_args, **_kw: folder / "final_dataset.csv"),
                patch.object(baseline, "checked_test_results", side_effect=lambda folder, *_: [folder.name]),
                patch.object(baseline, "train_seed") as train_seed,
                patch.object(baseline, "finalize"),
            ):
                study.run_condition(root, "gt/raw", ("integrated-standard",), [], "labels.json", {},
                                    (control, [], {}), {}, "reference", None, ([], [], {}), {})

            self.assertEqual([call.args[0] for call in train_seed.call_args_list], list(baseline.SEEDS))
            for call in train_seed.call_args_list:
                self.assertEqual(call.kwargs["output_root"], standard)
                self.assertEqual(call.kwargs["model_options"], study.options_for("geometry-depth"))
                self.assertIs(call.kwargs["external_signal"], external.return_value)
            self.assertEqual(calibrate.call_args.args[0], standard)
            comparison = compare.call_args
            self.assertEqual(comparison.args[0], root / "effects" / "integrated-standard")
            self.assertEqual(comparison.kwargs["control_profile"], "geometry-depth")
            self.assertEqual(comparison.args[2], {"geometry-depth": ["geometry-depth"],
                                                  "integrated-standard": ["integrated-standard"]})

    def test_green_threshold_retains_recall_at_the_control_precision(self):
        logits = torch.tensor([[0.0, 4.0, 0.0], [1.0, 1.1, 0.0], [0.0, 3.0, 1.0],
                               [0.0, 1.1, 1.0]])
        truth = torch.tensor([1, 0, 1, 2])
        self.assertEqual(score_signals(logits, truth)[PRECISION], 0.5)
        threshold = select_threshold([(logits, truth)], target_precision=0.9)
        highest_false_green = logits.softmax(dim=1)[[1, 3], 1].max()
        self.assertEqual(threshold, torch.nextafter(highest_false_green, torch.tensor(float("inf"))).item())
        result = score_signals(logits, truth, threshold)
        self.assertEqual(result[PRECISION], 1)
        self.assertEqual(result[RECALL], 1)
        self.assertEqual(result["red_as_green"], 0)
        self.assertEqual(result["no_light_as_green"], 0)

    def test_green_threshold_reports_an_unattainable_target(self):
        logits = torch.tensor([[0.0, 5.0, 0.0], [0.0, 3.0, 1.0]])
        truth = torch.tensor([2, 1])
        self.assertIsNone(select_threshold([(logits, truth)], target_precision=0.9))

    def test_every_profile_keeps_the_main_output_contract(self):
        self.assertEqual(study.choose_profiles(argparse.ArgumentParser(), None), tuple(study.PROFILES))
        self.assertEqual(study.choose_profiles(argparse.ArgumentParser(), ["integrated-lightweight"]),
                         ("integrated-lightweight",))
        counts = []
        images = torch.rand(1, 3, 64, 32)
        with torch.inference_mode():
            for profile in study.PROFILES:
                model = MultiTaskNet(pretrained=False, **study.options_for(profile)).eval()
                counts.append(sum(p.numel() for p in model.parameters()))
                out = model(images)
                self.assertEqual(set(out), {"depth", "objectness", "keypoints_reg", "light"})
                self.assertEqual(out["keypoints_reg"].shape, (1, 4, 4, 2))
                torch.testing.assert_close(out["light"], model.forward_light(images))
        self.assertEqual(counts, [5_704_228, 5_704_228, 3_941_668])

    def test_imvisible_sampler_preserves_class_counts_and_resume_order(self):
        records = [{"light": label} for label in LIGHT_MAP for _ in range(10)]
        sampler = SignalBatchSampler(SimpleNamespace(records=records), steps=3, seed=43)
        sampler.epoch = 42
        batches = list(sampler)
        for batch in batches:
            self.assertEqual(Counter(records[i]["light"] for i in batch), EXTERNAL_PER_CLASS)
        self.assertEqual(list(sampler), batches)
        sampler.epoch = 43
        self.assertNotEqual(list(sampler), batches)

    def test_one_joint_update_on_canonical_points_and_external_signal(self):
        reports = self.run_training_smoke(
            model_options=study.options_for("integrated-lightweight"),
            near_depth_range=study.NEAR_RANGE, geometry_weights=study.GEOMETRY_WEIGHTS,
        )
        self.assertEqual(len(reports), 1)
        validation, losses = reports[0]
        for key in ("depth", "geometry_midpoint", "geometry_angle", "external_light"):
            self.assertGreater(losses[key], 0.0)
            self.assertTrue(np.isfinite(losses[key]))
        self.assertIsNotNone(validation["point_angle_mae_deg"])

    def test_v2_trains_bbox_and_angle_before_adding_external_signal(self):
        reports = self.run_training_smoke(
            epochs=6, detection_start_epoch=study_v2.OWN_START, external_signal_start_epoch=study_v2.EXTERNAL_START,
            model_options=study_v2.MODEL_OPTIONS, near_depth_range=study_v2.NEAR_RANGE,
            geometry_weights=study_v2.GEOMETRY,
        )
        self.assertEqual(len(reports), 6)
        for validation, losses in reports:
            for key in ("depth", "bbox", "kpt", "geometry_angle", "light"):
                self.assertGreater(losses[key], 0.0)
                self.assertTrue(np.isfinite(losses[key]))
            self.assertEqual(losses["height"], 0.0)
            self.assertNotIn("geometry_midpoint", losses)
            self.assertIsNotNone(validation["point_angle_mae_deg"])
        self.assertEqual([losses["external_light"] for _, losses in reports[:5]], [0.0] * 5)
        self.assertGreater(reports[-1][1]["external_light"], 0.0)

    def test_v3_adds_only_one_output_at_initialization(self):
        torch.manual_seed(42)
        v2 = MultiTaskNet(pretrained=False, **study_v2.MODEL_OPTIONS).eval()
        expected_rng = torch.get_rng_state()
        torch.manual_seed(42)
        v3 = MultiTaskNet(pretrained=False, **V3.model_options).eval()
        torch.testing.assert_close(torch.get_rng_state(), expected_rng)
        self.assertEqual(sum(p.numel() for p in v3.parameters()), 5_710_396)
        inputs = torch.rand(1, 3, 64, 32)
        with torch.inference_mode():
            expected = v2(inputs)
            actual = v3(inputs)
        self.assertEqual(set(actual) - set(expected), {"angle_vector"})
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)

    def test_direct_angle_metrics_use_the_annotated_axis(self):
        target = torch.tensor([
            [[0., 0.], [0., 10.], [40., 0.], [40., 10.]],
            [[0., 0.], [10., 0.], [0., 20.], [10., 20.]],
            [[0., 0.], [10., 0.], [0., 0.], [10., 0.]],
        ])
        # Zero prediction counts as 90°, even on a short line. Degenerate GT is excluded.
        vectors = torch.tensor([[1., 0.], [0., 0.], [1., 0.]])
        errors, lengths, invalid = direct_angle_errors(vectors, target)
        torch.testing.assert_close(errors, torch.tensor([0., 90.]))
        self.assertEqual(invalid, 1)
        result = summarize_direct_angle([(errors, lengths, invalid)], True, True)
        self.assertEqual(result["direct_angle_mae_deg"], 45.0)
        self.assertEqual(result["direct_angle_nonshort_mae_deg"], 0.0)
        self.assertEqual(result["direct_angle_lt32_count"], 1)

    def test_v3_trains_and_evaluates_both_angles(self):
        reports = self.run_training_smoke(
            model_options=V3.model_options, near_depth_range=study_v2.NEAR_RANGE,
            geometry_weights=V3.geometry, external_signal_start_epoch=study_v2.EXTERNAL_START,
        )
        validation, losses = reports[0]
        self.assertGreater(losses["geometry_direct_angle"], 0.0)
        self.assertGreater(losses["geometry_angle"], 0.0)
        self.assertIsNotNone(validation["direct_angle_mae_deg"])
        self.assertIsNotNone(validation["point_angle_mae_deg"])
        self.assertEqual(losses["external_light"], 0.0)

    def test_search_candidate_sets_and_overlap(self):
        first = set(combinations("total", 2))
        second = set(combinations("task", 2))
        self.assertEqual((len(first), len(second), len(first & second), len(first | second)), (256, 256, 128, 384))
        all_configs = set(combinations("total", 3))
        self.assertEqual(len(all_configs), 2916)
        self.assertEqual(all_configs, set(combinations("task", 3)))
        self.assertTrue(first | second <= all_configs)

    def test_task_rank_selection_keeps_five_factors_fixed(self):
        expected = [
            Configuration("bbox-only", "none", "imvisible-v2", "four-point-direct", "near-2x",
                          "efficientnet_b0", "standard", "joint"),
            Configuration("bbox-only", "none", "none", "grid-direct", "entrance",
                          "efficientnet_b0", "standard", "joint"),
            Configuration("bbox-only", "none", "imvisible-v1", "midpoint-direct", "uniform",
                          "efficientnet_b0", "standard", "joint"),
        ]
        self.assertEqual(rank_configurations("task", [1, 2, 3]), expected)
        total = rank_configurations("total", [1, 2, 3])
        self.assertEqual([config.angle for config in total], ["four-point-direct", "midpoint-direct", "grid-direct"])
        self.assertEqual(set(total) & set(expected), {expected[0]})
        self.assertTrue(set(expected) | set(total) <= set(combinations("task", 3)))

    def test_search_uses_the_v1_signal_batch(self):
        records = [{"light": label} for label in LIGHT_MAP for _ in range(10)]
        sampler = SignalBatchSampler(SimpleNamespace(records=records), steps=1, seed=42, version=1)
        counts = Counter(records[index]["light"] for index in next(iter(sampler)))
        self.assertEqual(counts, {"Red": 8, "Green": 8})

    def test_search_composes_new_heads_with_alternative_encoders(self):
        cases = (
            Configuration("main-only", "photometric-flip", "none", "midpoint-direct", "entrance",
                          "mobileone_s0", "lightweight", "joint"),
            Configuration("bbox-height", "photometric", "imvisible-v1", "grid-direct", "uniform",
                          "tf_efficientnet_lite0", "standard", "joint"),
        )
        for config in cases:
            with self.subTest(config=config):
                settings = config.settings()
                settings["external_signal_start_epoch"] = 0
                reports = self.run_training_smoke(**settings)
                validation, losses = reports[0]
                self.assertIsNotNone(validation["point_angle_mae_deg"])
                self.assertIsNotNone(validation["direct_angle_mae_deg"])
                self.assertGreater(losses["geometry_direct_angle"], 0.0)
                if config.angle == "midpoint-direct":
                    self.assertGreater(losses["geometry_midpoint"], 0.0)
                    self.assertIn("depth_entrance", losses)
                    self.assertNotIn("kpt_px_canon", validation)
                else:
                    self.assertGreater(losses["height"], 0.0)
                    self.assertIn("kpt_px_canon", validation)

    def run_training_smoke(self, **overrides):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            height, width = IMG_SIZE
            img = root / "image.png"
            depth = root / "depth.npy"
            Image.new("RGB", (width, height), (30, 80, 120)).save(img)
            np.save(depth, np.full((height, width), 3500, dtype=np.uint16))
            rows, images, annotations = [], [], []
            splits = ("train", "train", "train", "train", "val", "val", "test", "test")
            for i, split in enumerate(splits):
                frame = f"20261211_123000_0_{i}"
                rows.append(dict(frame_id=frame, img_path=str(img), depth_path=str(depth),
                                 split=split, light=list(LIGHT_MAP)[i % 3], height_cm=120))
                images.append(dict(id=i, file_name=frame + ".png", width=width, height=height))
                annotations.append(dict(image_id=i, category_id=1, bbox=[64, 200, 128, 180],
                                        keypoints=[80, 365, 2, 183, 353, 2, 101, 215, 2, 151, 211, 2]))
            manifest = root / "dataset.csv"
            manifest.write_bytes(baseline.csv_data(rows))
            coco = root / "coco.json"
            baseline.write_json(coco, dict(images=images, annotations=annotations,
                                           categories=[dict(id=1, keypoints=["1", "2", "3", "4"])]))
            external_images = SignalImages([dict(file=img.name, light=label)
                                           for label in LIGHT_MAP for _ in range(8)], root)
            external = ExternalSignalTraining(external_images, steps=2, seed=42, num_workers=0)
            config = {**baseline.BASE_CFG, "csv_path": str(manifest), "coco_json": str(coco),
                      "epochs": 1, "batch_size": 2, "device": "cpu", "pretrained": False, "num_workers": 0,
                      "max_steps": 1, "detection_start_epoch": 0, "log_dir": str(root),
                      "ckpt_dir": str(root / "ckpt"), "depth_source": "gt", "kpt_order": "canonical",
                      **overrides}
            reports = []

            def record(epoch, model, optimizer, scheduler, validation, losses, seconds):
                reports.append((validation, losses))
                self.assertIsNotNone(model.light_head.weight.grad)
                coordinates = model.midpoint_head if hasattr(model, "midpoint_head") else model.kpt_head
                self.assertIsNotNone(coordinates.weight.grad)
                self.assertIsNotNone(model.depth_head.weight.grad)
                self.assertEqual(hasattr(model, "height_head"), overrides["model_options"].get("predict_height", False))
                if overrides["model_options"]["predict_bbox"]:
                    self.assertIsNotNone(model.bbox_head.weight.grad)
                if overrides["model_options"].get("direct_angle"):
                    self.assertGreater(model.angle_head.weight.grad.abs().sum().item(), 0.)
                    checkpoint = root / f"{baseline.run_name(config)}_last.pt"
                    torch.save(model.state_dict(), checkpoint)
                    result = evaluate_ckpt(str(checkpoint), str(manifest), str(coco), device="cpu",
                                           num_workers=0, model_options=overrides["model_options"], final_breakdown=True,
                                           entrance_breakdown=True, angle_length_breakdown=True, named_angle=True)
                    self.assertEqual(result["point_angle_count"], 2)
                    self.assertEqual(result["direct_angle_count"], 2)
                    self.assertEqual(result["direct_angle_ge64_count"], 2)
                    self.assertEqual("mean_iou" in result, overrides["model_options"]["predict_bbox"])

            train(config, epoch_hook=record, external_signal=external)
            return reports


if __name__ == "__main__":
    unittest.main()
