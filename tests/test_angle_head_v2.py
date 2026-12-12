import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from angle_head_v2 import FAMILIES
from dataset import IMG_SIZE, LIGHT_MAP
from evaluate_v3 import evaluate_ckpt, midpoint_angle_errors
from final_baseline import BASE_CFG, csv_data, run_name, write_json
from geometry_supervision import midpoints, midpoint_direction_loss, to_raw_order
from model import MultiTaskNet
from train_v3 import train


class AngleHeadTests(unittest.TestCase):
    def test_direct_head_and_grid_preserve_shared_initialization(self):
        def make(**options):
            torch.manual_seed(42)
            return MultiTaskNet(pretrained=False, predict_bbox=False, predict_height=False, **options).eval()

        standard = make()
        combined = make(geometry_representation="four-point-angle", keypoint_grid=True)
        images = torch.rand(1, 3, 64, 32)
        with torch.inference_mode():
            regular, changed = standard(images), combined(images)
        for key in regular:
            torch.testing.assert_close(regular[key], changed[key], rtol=0, atol=0)
        self.assertEqual(set(changed) - set(regular), {"angle_vector"})
        self.assertEqual(changed["angle_vector"].shape, (1, 4, 2))

    def test_named_pairs_and_midpoint_direction(self):
        # The raw pairs run top-to-bottom on opposite sides. Canonical pairs are top and bottom.
        raw = torch.tensor([[[0., 0.], [0., 4.], [4., 0.], [4., 4.]]])
        tensor_order = torch.tensor([[0, 2, 1, 3]])
        canonical = to_raw_order(raw, tensor_order)
        self.assertAlmostEqual(midpoint_angle_errors(canonical, raw)[0].item(), 90.)
        restored = to_raw_order(canonical, tensor_order)
        self.assertEqual(midpoint_angle_errors(restored, raw)[0].item(), 0.)
        mids = midpoints(raw)
        self.assertEqual(midpoint_direction_loss(mids.flip(1), mids).item(), 0.)

    def test_all_profiles_learn_and_evaluate_required_geometry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            height, width = IMG_SIZE
            image = root / "sample.png"
            depth = root / "depth.npy"
            Image.new("RGB", (width, height), (82, 130, 103)).save(image)
            np.save(depth, np.full((height, width), 3400, dtype=np.uint16))
            rows, images, annotations = [], [], []
            for index, split in enumerate(("train", "train", "train", "train", "val", "val", "test", "test")):
                frame = f"20261207_120000_0_{index}"
                rows.append(dict(frame_id=frame, img_path=str(image), depth_path=str(depth),
                                 split=split, light=list(LIGHT_MAP)[index % 3], height_cm=120))
                images.append(dict(id=index, file_name=frame + ".png", width=width, height=height))
                annotations.append(dict(image_id=index, category_id=1, bbox=[36, 150, 150, 230],
                                        keypoints=[40, 360, 2, 72, 155, 2, 147, 338, 2, 184, 144, 2]))
            manifest, coco = root / "data.csv", root / "data.json"
            manifest.write_bytes(csv_data(rows))
            write_json(coco, dict(images=images, annotations=annotations,
                                  categories=[dict(id=1, keypoints=["0", "1", "2", "3"])]))
            for arms in FAMILIES.values():
                for name, head in arms.items():
                    with self.subTest(profile=name):
                        output = root / name
                        config = {**BASE_CFG, **head.settings(), "csv_path": str(manifest), "coco_json": str(coco),
                                  "epochs": 1, "batch_size": 2, "device": "cpu", "pretrained": False,
                                  "num_workers": 0, "max_steps": 1, "detection_start_epoch": 0,
                                  "log_dir": str(output), "ckpt_dir": str(output), "depth_source": "gt",
                                  "kpt_order": "canonical"}
                        weight = output / f"{run_name(config)}_last.pt"

                        def record(epoch, model, optimizer, scheduler, validation, losses, seconds):
                            self.assertEqual(epoch, 1)
                            self.assertIsNotNone(validation["point_angle_mae_deg"])
                            self.assertFalse(hasattr(model, "height_head"))
                            self.assertFalse(hasattr(model, "bbox_head"))
                            for field in head.weights:
                                self.assertGreater(losses[f"geometry_{field}"], 0.0)
                            self.assertEqual("direct_angle_mae_deg" in validation, "direct_angle" in head.weights)
                            if head.grid:
                                self.assertGreater(model.spatial_kpt[-1].weight.grad.abs().sum().item(), 0.0)
                            torch.save(model.state_dict(), weight)

                        train(config, epoch_hook=record)
                        result = evaluate_ckpt(str(weight), str(manifest), str(coco), device="cpu", num_workers=0,
                                               geometry_representation=head.representation, final_breakdown=True,
                                               geometry_breakdown=True, named_angle=True)
                        self.assertEqual(result["point_angle_count"], 2)
                        self.assertEqual(result["midpoint_position_count"], 2)
                        self.assertEqual("direct_angle_mae_deg" in result, "direct_angle" in head.weights)
                        self.assertEqual("kpt_px_canon" in result, head.representation.startswith("four-point"))


if __name__ == "__main__":
    unittest.main()
