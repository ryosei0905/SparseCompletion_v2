import unittest

import numpy as np

from color_processing import ColorSchedule, PROFILES
from dataset import CrossingDataset


class ColorProcessingTest(unittest.TestCase):
    def test_color_only_and_deterministic(self):
        image = np.random.default_rng(3).integers(0, 256, (512, 256, 3), dtype=np.uint8)
        for profile in PROFILES:
            schedule = ColorSchedule(profile, 42)
            out = schedule.apply(image, 5)
            self.assertEqual(out.shape, image.shape)
            self.assertEqual(out.dtype, np.uint8)
            np.testing.assert_array_equal(out, schedule.apply(image, 5))

    def test_dataset_labels_and_geometry_unchanged(self):
        from pathlib import Path
        root = Path.home() / 'src/py/my/SparseCompletion_data'
        csv = root.parent / 'SparseCompletion_v2/.local/auxiliary_task_ablation_v1/main-only/gt_raw/final_dataset.csv'
        coco = root / 'final/valid/_annotations.coco.json'
        if not coco.exists():
            self.skipTest('COCO manifest unavailable')
        plain = CrossingDataset(csv, 'train', coco)
        altered = CrossingDataset(csv, 'train', coco,
                                  color_schedule=ColorSchedule('saturation', 42))
        before, after = plain[0], altered[0]
        for key in ('depth', 'depth_mask', 'keypoints', 'bbox', 'light', 'obj_mask'):
            self.assertTrue((before[key] == after[key]).all(), key)
        self.assertFalse((before['image'] == after['image']).all())


if __name__ == '__main__':
    unittest.main()
