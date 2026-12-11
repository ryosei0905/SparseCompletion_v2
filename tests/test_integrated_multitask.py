import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

import final_baseline as baseline
import integrated_multitask as study
from dataset import IMG_SIZE, LIGHT_MAP
from model import MultiTaskNet
from signal_calibration import PRECISION, RECALL, score_signals, select_threshold
from signal_imvisible import EXTERNAL_PER_CLASS, ExternalSignalTraining, SignalBatchSampler, SignalImages
from train_v3 import train


class IntegratedMultitaskTests(unittest.TestCase):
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
        profile = "integrated-lightweight"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            height, width = IMG_SIZE
            img = root / "image.png"
            depth = root / "depth.npy"
            Image.new("RGB", (width, height), (30, 80, 120)).save(img)
            np.save(depth, np.full((height, width), 3500, dtype=np.uint16))
            rows, images, annotations = [], [], []
            for i in range(6):
                frame = f"20261211_123000_0_{i}"
                rows.append(dict(frame_id=frame, img_path=str(img), depth_path=str(depth),
                                 split="train" if i < 4 else "val", light=list(LIGHT_MAP)[i % 3], height_cm=120))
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
                      "model_options": study.options_for(profile), "near_depth_range": study.NEAR_RANGE,
                      "geometry_weights": study.GEOMETRY_WEIGHTS}
            reports = []

            def record(epoch, model, optimizer, scheduler, validation, losses, seconds):
                reports.append((validation, losses))
                self.assertIsNotNone(model.light_head.weight.grad)
                self.assertIsNotNone(model.kpt_head.weight.grad)
                self.assertIsNotNone(model.depth_head.weight.grad)

            train(config, epoch_hook=record, external_signal=external)
            self.assertEqual(len(reports), 1)
            validation, losses = reports[0]
            for key in ("depth", "geometry_midpoint", "geometry_angle", "external_light"):
                self.assertGreater(losses[key], 0.0)
                self.assertTrue(np.isfinite(losses[key]))
            self.assertIsNotNone(validation["point_angle_mae_deg"])


if __name__ == "__main__":
    unittest.main()
