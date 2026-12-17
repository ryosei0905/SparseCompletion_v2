import unittest

from tflite_quantization import CALIBRATION_PER_CLASS, SAMPLE_CLASSES, calibration_records


class CalibrationSelectionTest(unittest.TestCase):
    def samples(self, split):
        return [
            {"split": split, "light": light, "frame_id": f"{split}-{light}-{index:03}",
             "pixel_sha256": f"{split}-{light}-{index:03}"}
            for light in SAMPLE_CLASSES
            for index in range(CALIBRATION_PER_CLASS + 4)
        ]

    def test_selects_balanced_deterministic_training_images(self):
        rows = self.samples("train") + self.samples("val") + self.samples("test")
        selected = calibration_records(rows)
        self.assertEqual(selected, calibration_records(list(reversed(rows))))
        self.assertEqual({row["split"] for row in selected}, {"train"})
        for label in SAMPLE_CLASSES:
            self.assertEqual(sum(row["light"] == label for row in selected), CALIBRATION_PER_CLASS)

    def test_rejects_duplicate_calibration_images(self):
        rows = self.samples("train")
        for row in rows:
            row["pixel_sha256"] = "duplicate"
        with self.assertRaisesRegex(ValueError, "Repeated image"):
            calibration_records(rows)


if __name__ == "__main__":
    unittest.main()
