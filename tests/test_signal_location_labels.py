import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from model import MultiTaskNet
from signal_location_labels import FIELDNAMES, load_labels, location_loss


class SignalLocationLabelsTest(unittest.TestCase):
    def test_rejects_test_split_and_accepts_train_labels(self):
        rows = [dict(frame_id="train-red", split="train", light="Red", img_path="unused"),
                dict(frame_id="train-green", split="train", light="Green", img_path="unused"),
                dict(frame_id="test-red", split="test", light="Red", img_path="unused")]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "boxes.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
                writer.writeheader()
                for frame_id, light in (("train-red", "Red"), ("train-green", "Green")):
                    writer.writerow(dict(frame_id=frame_id, light=light, img_path="unused",
                                         x=.5, y=.5, w=.2, h=.2, approved=1))
            labels, counts = load_labels(path, rows)
            self.assertEqual(counts, {"Red": 1, "Green": 1})
            predicted = torch.zeros(2, 4, requires_grad=True)
            loss = location_loss(predicted, ["train-red", "train-green"], labels)
            self.assertGreater(loss.item(), 0)
            loss.backward()
            self.assertGreater(predicted.grad.abs().sum().item(), 0)
            with path.open("a", newline="") as stream:
                csv.writer(stream).writerow(["test-red", "Red", "unused", .5, .5, .2, .2, 1])
            with self.assertRaisesRegex(ValueError, "non-training"):
                load_labels(path, rows)

    def test_auxiliary_model_shape(self):
        model = MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False,
                             signal_location_aux=True).eval()
        with torch.no_grad():
            out = model(torch.zeros(1, 3, 64, 32))
        self.assertEqual(out["signal_location"].shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
