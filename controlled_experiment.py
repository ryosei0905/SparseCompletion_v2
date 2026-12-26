"""Run one isolated experiment against the saved auxiliary-task main-only control."""

import argparse
import json
from pathlib import Path
from statistics import mean

from filelock import FileLock
import torch

import aux_ablation
import final_baseline as baseline
from experiment_config import EXPERIMENT_SLUG, VARIANTS
from signal_location_labels import load_labels, write_template


def reference_for(condition, dataset, reference_root):
    folder = reference_root / ".local/auxiliary_task_ablation_v1/main-only" / condition.replace("/", "_")
    protocol = baseline.read_json(folder / "protocol.json")
    expected = {"dataset": dataset, "epochs": baseline.EPOCHS,
                "seeds": list(baseline.SEEDS), "batch_size": 32, "precision": "FP32",
                "model_options": {"predict_bbox": False, "predict_height": False}}
    for key, value in expected.items():
        if protocol[key] != value:
            raise ValueError(f"main-only reference differs for {condition}: {key}")
    lock_path = folder / "selection_lock.json"
    lock = baseline.read_json(lock_path)
    rows = baseline.checked_test_results(folder, condition, lock)
    return rows, lock["reference_validation_mean"], baseline.digest(lock_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path.home() / "src/py/my/SparseCompletion_data")
    parser.add_argument("--reference-root", type=Path,
                        help="Checkout holding the saved main-only results; defaults to data-root sibling")
    parser.add_argument("--condition", nargs="+", action="extend", choices=baseline.CONDITIONS,
                        help="One or more GT/pseudo x raw/canonical conditions (default: all)")
    parser.add_argument("--variant", nargs="+", action="extend", choices=tuple(VARIANTS),
                        help="One or more experiment variants (default: all)")
    parser.add_argument("--verify", action="store_true", help="Check inputs without training")
    parser.add_argument("--make-template", action="store_true",
                        help="Create a worksheet for the original training images; no training")
    parser.add_argument("--signal-boxes", type=Path,
                        help="Reviewed, approved train-only signal box CSV")
    args = parser.parse_args()
    conditions = [name for name in baseline.CONDITIONS
                  if args.condition is None or name in args.condition]
    variants = [name for name in VARIANTS if args.variant is None or name in args.variant]
    data_root = args.data_root.resolve()
    reference_root = (args.reference_root or data_root.parent / "SparseCompletion_v2").resolve()
    rows, coco, dataset = baseline.final_inputs(data_root)
    if args.make_template:
        target = data_root / "annotations/final/signal_boxes_train_template.csv"
        print(f"Created {write_template(rows, target)} train-only rows: {target}")
        return
    boxes_path = (args.signal_boxes or data_root / "annotations/final/signal_boxes_train.csv").resolve()
    if not boxes_path.is_file():
        parser.error(f"Signal location labels are missing: {boxes_path}; run --make-template first")
    boxes, box_counts = load_labels(boxes_path, rows)
    boxes_hash = baseline.digest(boxes_path)
    baseline.GRID = reference_root / ".local/final_import_grid_100_fp32"
    reference = {condition: reference_for(condition, dataset, reference_root)
                 for condition in conditions}
    teacher_rows = rows
    teacher_hash = None
    if any(condition.startswith("pseudo/") for condition in conditions):
        teacher_rows, teacher_hash = aux_ablation.teacher_manifest(rows)
    output = baseline.ROOT / ".local" / EXPERIMENT_SLUG
    if args.verify:
        print(json.dumps({"experiment": EXPERIMENT_SLUG, "variants": variants,
                          "conditions": conditions, "seeds": baseline.SEEDS,
                          "epochs": baseline.EPOCHS, "batch_size": 32, "precision": "FP32",
                          "dataset": dataset, "reference_root": str(reference_root),
                          "signal_box_counts": box_counts, "signal_boxes_sha256": boxes_hash,
                          "teacher_sha256": teacher_hash, "cuda_available": torch.cuda.is_available()},
                         indent=2, ensure_ascii=False))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        for variant in variants:
            spec = VARIANTS[variant]
            for condition in conditions:
                source, order = condition.split("/")
                control_rows, control_validation, control_hash = reference[condition]
                folder = output / variant / condition.replace("/", "_")
                model_options = {"predict_bbox": False, "predict_height": False,
                                 **spec.get("model_options", {})}
                training_options = dict(spec.get("training_options", {}),
                                        signal_boxes_path=str(boxes_path))
                encoder_name = spec.get("encoder_name", "efficientnet_b0")
                csv_path = baseline.prepare_run(
                    folder, teacher_rows if source == "pseudo" else rows, dataset,
                    extra_sources=("controlled_experiment.py", "experiment_config.py", "experiment_loss.py",
                                   "signal_location_labels.py"),
                    depth_source=source, kpt_order=order, model_options=model_options,
                    training_options=training_options, encoder_name=encoder_name,
                    main_only_reference_sha256=control_hash,
                    signal_boxes_sha256=boxes_hash, signal_box_counts=box_counts,
                    teacher_coverage_sha256=teacher_hash if source == "pseudo" else None)
                if (folder / "test_summary.json").is_file():
                    lock = baseline.read_json(folder / "selection_lock.json")
                    trained_rows = baseline.checked_test_results(folder, condition, lock)
                    print(f"Reusing completed {variant} {condition}", flush=True)
                else:
                    runs = {seed: baseline.train_seed(
                        seed, csv_path, coco, output_root=folder,
                        depth_source=source, kpt_order=order, model_options=model_options,
                        training_options=training_options, encoder_name=encoder_name)
                        for seed in baseline.SEEDS}
                    trained_rows = baseline.finalize(
                        runs, csv_path, coco, output_root=folder,
                        reference=control_validation, reference_hash=control_hash,
                        model_options=model_options)
                keys = ("point_angle_mae_deg", "2-5m_RMSE", "light_macro_f1",
                        "light_Green_precision", "light_Green_recall", "light_Green_f1",
                        "light_Red_precision", "light_Red_recall", "light_Red_f1",
                        "light_No-Light_precision", "light_No-Light_recall", "light_No-Light_f1")
                comparison = {key: {"main_only": mean(float(row[key]) for row in control_rows),
                                    "experiment": mean(float(row[key]) for row in trained_rows)}
                              for key in keys}
                baseline.write_json(folder / "main_only_comparison.json", {
                    "condition": condition, "variant": variant, "reference_sha256": control_hash,
                    "dataset": dataset, "metrics": comparison,
                    "delta_definition": "experiment minus main-only"})
                print(f"Comparison saved: {folder / 'main_only_comparison.json'}", flush=True)


if __name__ == "__main__":
    main()
