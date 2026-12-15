from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from augmentation import MatchedPairSampler, PAIRED_FULL, PAIRED_MATCHED, TrainingAugmentation, updates_per_epoch
from dataset import CrossingDataset
from final_baseline import csv_data, write_json


class PairedAugmentationTest(unittest.TestCase):
    def test_paired_dataset_has_two_synchronized_views_per_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rgb, depth, teacher = (root / name for name in ("rgb.png", "depth.npy", "teacher.npy"))
            Image.new("RGB", (64, 32), (40, 96, 192)).save(rgb)
            values = np.full((32, 64), 2300., dtype=np.float32)
            values[:, :8] = 20000.
            np.save(depth, values)
            np.save(teacher, np.broadcast_to(np.linspace(2., 4., 64, dtype=np.float32), values.shape))
            frame = "20261216_120000_0_1"
            manifest, coco = root / "dataset.csv", root / "coco.json"
            manifest.write_bytes(csv_data([dict(frame_id=frame, split="train", img_path=str(rgb),
                                                depth_path=str(depth), teacher_path=str(teacher),
                                                light="Green", height_cm=120)]))
            write_json(coco, dict(
                images=[dict(id=1, file_name=frame + ".png", width=64, height=32)],
                annotations=[dict(image_id=1, category_id=1, bbox=[4, 8, 12, 16],
                                  keypoints=[5, 22, 2, 14, 22, 2, 7, 10, 2, 12, 10, 2])],
                categories=[dict(id=1, keypoints=["1", "2", "3", "4"])]))
            transform = TrainingAugmentation(PAIRED_FULL, seed=42)
            dataset = CrossingDataset(manifest, "train", coco, img_size=values.shape, use_teacher=True,
                                      augmentation=transform)
            self.assertEqual(len(dataset), 2)
            original, reflected = dataset[0], dataset[1]
            self.assertEqual(original["frame_id"], reflected["frame_id"])
            self.assertEqual(original["light"].item(), reflected["light"].item())
            for key in ("depth", "depth_mask", "teacher"):
                torch.testing.assert_close(reflected[key], original[key].flip(-1))
            torch.testing.assert_close(reflected["bbox"][0, 0], 1 - original["bbox"][0, 0])
            expected = original["keypoints"][0, [1, 0, 3, 2]].clone()
            expected[:, 0] = 1 - expected[:, 0]
            torch.testing.assert_close(reflected["keypoints"][0], expected)
            for view, sample in enumerate((original, reflected)):
                flip, brightness, contrast = transform.parameters(view)
                self.assertEqual(flip, bool(view))
                pixel = torch.tensor([40., 96., 192.]) / 255.
                expected_rgb = (((pixel - .5) * contrast + .5) * brightness).clamp(0, 1)
                torch.testing.assert_close(sample["image"][:, 0, 0], expected_rgb)

    def test_paired_budgets_cover_both_orientations_and_keep_full_tail(self):
        image_count, batch_size = 7, 4
        samples = list(range(2 * image_count))
        full_loader = DataLoader(samples, batch_size=batch_size, drop_last=False)
        self.assertEqual(len(full_loader), updates_per_epoch(PAIRED_FULL, image_count, batch_size))
        self.assertEqual(sorted(torch.cat(list(full_loader)).tolist()), samples)

        generator = torch.Generator().manual_seed(42)
        sampler = MatchedPairSampler(image_count, batch_size, generator)
        matched_loader = DataLoader(samples, batch_size=batch_size, sampler=sampler, drop_last=True)
        self.assertEqual(len(matched_loader), updates_per_epoch(PAIRED_MATCHED, image_count, batch_size))
        first = torch.cat(list(matched_loader)).tolist()
        self.assertEqual(len(first), 4)
        self.assertTrue(all((index ^ 1) in first for index in first))
        generator.manual_seed(42)
        self.assertEqual(first, torch.cat(list(matched_loader)).tolist())


if __name__ == "__main__":
    unittest.main()
