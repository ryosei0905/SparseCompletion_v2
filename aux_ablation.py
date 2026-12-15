"""Run the three auxiliary-head ablations against the completed imported grid."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import torch

import final_baseline as baseline
from dataset import LIGHT_MAP


VARIANTS = {
    "main-only": {"predict_bbox": False, "predict_height": False},
    "bbox-only": {"predict_bbox": True, "predict_height": False},
    "height-only": {"predict_bbox": False, "predict_height": True},
}
IMPORTED = "bbox-and-height"
IMPORT_REVISION = "d08ee487fca43cc28801ad8d7486b9f16b4100bb"
OUTPUT = baseline.WORKSPACE / ".local/auxiliary_task_ablation_v1"
COMPARISON_METRICS = (
    *baseline.METRICS, "RMSE", "0-5m_RMSE", "point_angle_nonshort_mae_deg",
    "kpt_px_canon", "light_acc", "objectness_f1",
    *(f"light_{label}_{metric}" for label in LIGHT_MAP for metric in ("precision", "recall", "f1")),
)


def teacher_manifest(rows):
    """Use the imported grid's train-only teacher paths and verify the existing hashes."""
    rows = [
        dict(row, teacher_path=str(baseline.GRID / "teachers" / (row["frame_id"] + ".npy"))
             if row["split"] == "train" else "")
        for row in rows
    ]
    path = baseline.GRID / "teacher_coverage.json"
    coverage = baseline.read_json(path)
    training_ids = {row["frame_id"] for row in rows if row["split"] == "train"}
    teachers = set(coverage["labels_sha256"])
    skipped = set(coverage["skipped_insufficient_sensor_depth"])
    if (teachers & skipped or (teachers | skipped) != training_ids
            or len(teachers) != coverage["teacher_frames"] or len(training_ids) != coverage["train_frames"]):
        raise ValueError("The imported teacher coverage does not match the shared training split")
    baseline.verify_teachers(rows, Path(coverage["snapshot"]))
    return rows, baseline.digest(path)


def imported_results(rows, dataset, *, use_pseudo):
    raw, reference, lock_hash = baseline.saved_baseline(dataset)
    base_protocol = baseline.read_json(baseline.RESULTS / "protocol.json")
    grid_protocol = baseline.read_json(baseline.GRID / "protocol.json")
    expected = dict(dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                    batch_size=baseline.BASE_CFG["batch_size"], precision="FP32",
                    torch_version=str(torch.__version__))
    if any(protocol[k] != value for protocol in (base_protocol, grid_protocol)
           for k, value in expected.items()):
        raise ValueError("The imported grid does not match the current dataset or runtime protocol")
    if (grid_protocol["reference_lock_sha256"] != lock_hash
            or sha256(baseline.csv_data(rows)).hexdigest() != base_protocol["effective_csv_sha256"]):
        raise ValueError("The imported training inputs or validation reference differ")
    results = {"gt/raw": raw}
    for condition in baseline.CONDITIONS[1:]:
        result = baseline.completed_condition(condition, lock_hash)
        if result is None:
            raise ValueError(f"Complete the imported {condition} before starting this comparison")
        results[condition] = result
    teacher_hash = None
    if use_pseudo:
        rows, teacher_hash = teacher_manifest(rows)
        if sha256(baseline.csv_data(rows)).hexdigest() != grid_protocol["effective_csv_sha256"]:
            raise ValueError("The pseudo training inputs differ from the imported grid")
    return rows, results, reference, lock_hash, teacher_hash


def write_comparison(results, reference_hash, *, output=None, control=IMPORTED,
                     control_revision=IMPORT_REVISION, delta_label="ablation_minus_imported"):
    output = output or OUTPUT
    table = []
    summary = {}
    for variant, conditions in results.items():
        for condition, group in conditions.items():
            matched = {row["seed"]: row for row in results[control][condition]}
            differences = {metric: [] for metric in COMPARISON_METRICS}
            for row in group:
                prior = matched[row["seed"]]
                entry = {"model": variant, "condition": condition, "seed": row["seed"],
                         "selected_epoch": row["selected_epoch"]}
                for metric, paired in differences.items():
                    value = float(row[metric])
                    delta = value - float(prior[metric])
                    entry.update({metric: value, f"delta_{metric}": delta})
                    paired.append(delta)
                table.append(entry)
            summary.setdefault(variant, {})[condition] = {
                "selected_epochs": {str(row["seed"]): int(row["selected_epoch"]) for row in group},
                "mean": {key: mean(float(row[key]) for row in group) for key in COMPARISON_METRICS},
                "paired_delta_mean": {key: mean(values) for key, values in differences.items()},
                "paired_delta_sd": {key: stdev(values) for key, values in differences.items()},
            }
    (output / "comparison.csv").write_bytes(baseline.csv_data(table))
    baseline.write_json(output / "comparison.json", {
        "import_commit": IMPORT_REVISION, "control_commit": control_revision, "control_model": control,
        "reference_lock_sha256": reference_hash,
        "dataset_id": baseline.DATASET_ID, "test_images": baseline.SPLIT_SIZES["test"],
        "seeds": list(baseline.SEEDS), "delta": delta_label,
        "models": summary,
    })


def run_grid(variants, conditions, rows, coco, dataset, comparison):
    teacher_rows, imported, reference, lock_hash, teacher_hash = comparison
    results = {IMPORTED: imported}
    for variant, options in VARIANTS.items():
        saved = {}
        for condition in baseline.CONDITIONS:
            folder = OUTPUT / variant / condition.replace("/", "_")
            source, order = condition.split("/")
            requested = variant in variants and condition in conditions
            csv_path = folder / "final_dataset.csv"
            if requested:
                csv_path = baseline.prepare_run(
                    folder, teacher_rows if source == "pseudo" else rows, dataset,
                    extra_sources=("aux_ablation.py",), depth_source=source, kpt_order=order,
                    model_options=options, import_commit=IMPORT_REVISION, reference_lock_sha256=lock_hash,
                    teacher_coverage_sha256=teacher_hash if source == "pseudo" else None,
                )
            if (folder / "test_summary.json").is_file():
                lock = baseline.read_json(folder / "selection_lock.json")
                protocol = baseline.read_json(folder / "protocol.json")
                if (lock["imported_reference_lock_sha256"] != lock_hash
                        or protocol["dataset"] != dataset or protocol["model_options"] != options):
                    raise ValueError(f"Saved {variant} {condition} uses a different protocol")
                saved[condition] = baseline.checked_test_results(folder, condition, lock)
                if requested:
                    print(f"Reusing completed {variant} {condition}", flush=True)
            elif requested:
                print(f"Training {variant} {condition}", flush=True)
                runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                                 depth_source=source, kpt_order=order,
                                                 model_options=options) for seed in baseline.SEEDS}
                baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                                  reference_hash=lock_hash, model_options=options)
                lock = baseline.read_json(folder / "selection_lock.json")
                saved[condition] = baseline.checked_test_results(folder, condition, lock)
        if saved:
            results[variant] = saved
        write_comparison(results, lock_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--variant", nargs="+", action="extend", choices=tuple(VARIANTS),
                        help="Choose one or more model variants (default: all three)")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=baseline.CONDITIONS, help="Choose one or more input conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Verify inputs and the imported run without training")
    args = parser.parse_args()
    variants = tuple(v for v in VARIANTS if args.variant is None or v in args.variant)
    conditions = tuple(c for c in baseline.CONDITIONS if args.condition is None or c in args.condition)
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    comparison = imported_results(rows, dataset, use_pseudo=any(c.startswith("pseudo/") for c in conditions))
    if args.verify:
        print(json.dumps({
            "dataset": dataset, "variants": variants, "conditions": conditions,
            "new_runs": len(variants) * len(conditions) * len(baseline.SEEDS),
            "reused_model": IMPORTED, "reference_lock_sha256": comparison[3],
            "teacher_coverage_sha256": comparison[4],
            "seeds": baseline.SEEDS, "epochs": baseline.EPOCHS, "precision": "FP32",
            "batch_size": baseline.BASE_CFG["batch_size"], "cuda_available": torch.cuda.is_available(),
        }, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        run_grid(variants, conditions, rows, coco, dataset, comparison)


if __name__ == "__main__":
    main()
