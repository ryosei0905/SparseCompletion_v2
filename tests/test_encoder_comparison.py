import argparse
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
    def test_condition_selection_defaults_to_all_and_accepts_multiple_values(self):
        parser = argparse.ArgumentParser()
        study.add_condition_argument(parser)
        for args in ([], ["--condition", "all"]):
            self.assertEqual(study.choose_conditions(parser, parser.parse_args(args).condition), baseline.CONDITIONS)
        args = parser.parse_args(["--condition", "PSEUDO/RAW", "gt/canonical", "pseudo/raw"])
        self.assertEqual(study.choose_conditions(parser, args.condition), ("gt/canonical", "pseudo/raw"))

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
        condition = "pseudo/canonical"
        with TemporaryDirectory() as tmp, patch.object(exporter, "git", return_value=b"model source"):
            root = Path(tmp)
            local, output = root / "local", root / "export"
            folder = local / study.EXPERIMENT / "pseudo_canonical" / encoder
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

            jobs = exporter.collect_jobs((BRANCH,), local, output, (condition,), (42,), encoder, (sample,))
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0].options, {**study.MODEL_OPTIONS, "encoder_name": encoder})
            self.assertEqual(jobs[0].checkpoint, weight)
            self.assertEqual(jobs[0].condition, condition)

    def test_training_dispatch_uses_the_selected_teacher_and_point_order(self):
        encoder = "mobileone_s0"
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            control = output / "b0"
            control.mkdir()
            (control / "selection_lock.json").write_text("{}", encoding="utf-8")
            (control / "test_results.csv").write_text("", encoding="utf-8")
            folder = output / encoder
            folder.mkdir()
            baseline.write_json(folder / "selection_lock.json", {"imported_reference_lock_sha256": "reference"})
            with (
                patch.object(study, "control_rows_with_diagnostics", return_value=[]),
                patch.object(baseline, "prepare_run", return_value=folder / "final_dataset.csv") as prepare,
                patch.object(baseline, "train_seed") as train,
                patch.object(baseline, "finalize"),
                patch.object(baseline, "checked_test_results", return_value=[{"encoder": encoder}]) as test,
                patch.object(study, "write_paired_comparison"),
            ):
                study.train_encoders(output, "pseudo/canonical", [encoder], [], "labels.json", {},
                                     (control, [], {}), {}, "reference", "teacher")
            self.assertEqual(prepare.call_args.kwargs["teacher_coverage_sha256"], "teacher")
            self.assertEqual([call.args[0] for call in train.call_args_list], list(baseline.SEEDS))
            for call in train.call_args_list:
                self.assertEqual(call.kwargs["depth_source"], "pseudo")
                self.assertEqual(call.kwargs["kpt_order"], "canonical")
            self.assertEqual(test.call_args.args[1], "pseudo/canonical")


if __name__ == "__main__":
    unittest.main()
