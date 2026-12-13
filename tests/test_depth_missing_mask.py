import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from dataset import CrossingDataset
from loss import SoftDeltaLoss
from train import depth_loss_fn


class DepthMissingMaskTest(unittest.TestCase):
    def test_only_original_valid_sensor_depth_supervises_the_loss(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            rgb = root / "frame.png"
            depth = root / "depth.npy"
            manifest = root / "dataset.csv"
            coco = root / "coco.json"
            values = np.array([[0, -1000, 1, 2000, 4999, 19999, 20000, np.nan, np.inf, -np.inf]],
                              dtype=np.float32)
            Image.new("RGB", (values.size, 1)).save(rgb)
            np.save(depth, values)
            coco.write_text(json.dumps(dict(images=[], annotations=[], categories=[])), encoding="utf-8")
            row = dict(frame_id="frame", height_cm=120, split="train", img_path=rgb,
                       depth_path=depth, light="No-Light")
            with manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
                writer.writerow(row)

            sample = CrossingDataset(manifest, "train", coco, img_size=values.shape)[0]
            mask = sample["depth_mask"].bool()
            self.assertEqual(mask.flatten().tolist(), [False, False, True, True, True, True,
                                                       False, False, False, False])
            torch.testing.assert_close(sample["depth"][mask], torch.tensor([0.001, 2., 4.999, 19.999]))

            batch = {field: sample[field].unsqueeze(0) for field in ("depth", "depth_mask")}
            pred = torch.full_like(batch["depth"], 3., requires_grad=True)
            loss, _, _ = depth_loss_fn(SoftDeltaLoss(), pred, batch, w_teacher=0.0)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            valid = batch["depth_mask"].bool()
            self.assertEqual(torch.count_nonzero(pred.grad[~valid]).item(), 0)
            self.assertGreater(torch.count_nonzero(pred.grad[valid]).item(), 0)


if __name__ == "__main__":
    unittest.main()
