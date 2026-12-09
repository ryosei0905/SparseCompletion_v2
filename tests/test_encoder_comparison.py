from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import encoder_comparison as study
from encoder_tflite import BRANCH
import export_branch_tflite as exporter
import final_baseline as baseline
from evaluate_v3 import parse_v3_name


class EncoderComparisonTests(unittest.TestCase):
    def test_named_selection_always_includes_the_saved_control(self):
        self.assertEqual(study.choose_encoders(None), study.ENCODERS)
        self.assertEqual(study.choose_encoders(["mobileone_s0", "mobileone_s0"]),
                         (study.CONTROL_ENCODER, "mobileone_s0"))

    def test_train_seed_passes_encoder_and_keeps_the_default_for_existing_callers(self):
        for options, expected in (({}, study.CONTROL_ENCODER), ({"encoder_name": "mobilenetv3_small_100"},
                                                               "mobilenetv3_small_100")):
            with self.subTest(expected=expected), TemporaryDirectory() as tmp, patch.object(baseline, "train") as train:
                _, _, run = baseline.train_seed(42, "dataset.csv", "labels.json",
                                                 output_root=Path(tmp), **options)
                self.assertEqual(train.call_args.args[0]["encoder_name"], expected)
                self.assertEqual(parse_v3_name(run + "_last.pt")["encoder"], expected)

    def test_exporter_uses_the_encoder_in_the_saved_protocol(self):
        encoder = "mobileone_s0"
        with TemporaryDirectory() as tmp, patch.object(exporter, "git", return_value=b"model source"):
            root = Path(tmp)
            local, output = root / "local", root / "export"
            folder = local / study.EXPERIMENT / "gt_raw" / encoder
            folder.mkdir(parents=True)
            sample = root / "sample.png"
            sample.write_bytes(b"input")
            weight = folder / "weights.pt"
            weight.write_bytes(b"weights")
            baseline.write_json(folder / "selection_lock.json", {"selected": {"42": {
                "epoch": 62, "evaluation_weights": weight.name, "sha256": exporter.digest(weight),
            }}})
            baseline.write_json(folder / "test_summary.json", {"selected_epochs": {"42": 62}})
            baseline.write_json(folder / "protocol.json", {"encoder_name": encoder, "model_options": study.MODEL_OPTIONS})

            jobs = exporter.collect_jobs((BRANCH,), local, output, (study.CONDITION,), (42,), encoder, (sample,))
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].options, {**study.MODEL_OPTIONS, "encoder_name": encoder})
            self.assertEqual(jobs[0].checkpoint, weight)


if __name__ == "__main__":
    unittest.main()
