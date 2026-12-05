"""Compare auxiliary midpoint and angle losses across the four imported conditions."""

import argparse
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import torch

import final_baseline as baseline
from evaluate_v3 import ANGLE_LENGTH_BANDS, LIGHT_NAMES, evaluate_ckpt


OUTPUT = baseline.ROOT / ".local/angle_four_point_v1"
CONTROL = "four-point-only"
CONTROL_REVISION = "d08ee487fca43cc28801ad8d7486b9f16b4100bb"
MIDPOINT_WEIGHT = 1.0
ANGLE_WEIGHT = 0.1
PROFILES = {
    "midpoint": {"midpoint": MIDPOINT_WEIGHT},
    "angle": {"angle": ANGLE_WEIGHT},
    "midpoint-angle": {"midpoint": MIDPOINT_WEIGHT, "angle": ANGLE_WEIGHT},
}
EXTRA_SOURCES = ("angle_four_point.py", "geometry_supervision.py")
METRICS = (
    *baseline.METRICS, "point_angle_nonshort_mae_deg", "point_angle_count",
    "point_angle_invalid_predictions", "kpt_px_idx", "kpt_px_canon",
    "midpoint_mae_px", "end_midpoint_mae_px", "start_midpoint_mae_px", "midpoint_position_count",
    "RMSE", "light_acc", "objectness_f1",
    *(f"light_{label}_{metric}" for label in LIGHT_NAMES for metric in ("precision", "recall", "f1")),
    *(f"angle_{label}_{metric}" for label, _, _ in ANGLE_LENGTH_BANDS
      for metric in ("count", "invalid_predictions", "mae_deg", "p90_deg")),
)


def checked_controls(rows, dataset, conditions):
    original, reference, ref_hash = baseline.saved_baseline(dataset)
    protocol = baseline.read_json(baseline.RESULTS / "protocol.json")
    if (protocol["effective_csv_sha256"] != sha256(baseline.csv_data(rows)).hexdigest()
            or protocol["torch_version"] != str(torch.__version__)):
        raise ValueError("The GT/raw comparison requires the original data and PyTorch version")
    controls = {"gt/raw": (baseline.RESULTS, original)}
    grid_conditions = [condition for condition in conditions if condition != "gt/raw"]
    grid_rows = []
    teacher_hash = None
    if grid_conditions:
        grid_rows = [dict(row, teacher_path=str(baseline.GRID / "teachers" / (row["frame_id"] + ".npy"))
                          if row["split"] == "train" else "") for row in rows]
        grid_protocol = baseline.read_json(baseline.GRID / "protocol.json")
        expected = dict(dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                        batch_size=baseline.BASE_CFG["batch_size"], precision="FP32",
                        torch_version=str(torch.__version__), reference_lock_sha256=ref_hash,
                        effective_csv_sha256=sha256(baseline.csv_data(grid_rows)).hexdigest())
        if any(grid_protocol[key] != value for key, value in expected.items()):
            raise ValueError("The imported condition grid differs from the current input protocol")
        for condition in grid_conditions:
            saved = baseline.completed_condition(condition, ref_hash)
            if saved is None:
                raise ValueError(f"The imported {condition} control is missing")
            controls[condition] = (baseline.GRID / condition.replace("/", "_"), saved)
        if any(condition.startswith("pseudo/") for condition in grid_conditions):
            path = baseline.GRID / "teacher_coverage.json"
            coverage = baseline.read_json(path)
            expected_frames = {r["frame_id"] for r in rows if r["split"] == "train"}
            labels = set(coverage["labels_sha256"])
            skipped = set(coverage["skipped_insufficient_sensor_depth"])
            if labels & skipped or (labels | skipped) != expected_frames:
                raise ValueError("Imported teacher coverage differs from the training split")
            baseline.verify_teachers(grid_rows, Path(coverage["snapshot"]))
            teacher_hash = baseline.digest(path)
    return controls, reference, ref_hash, grid_rows, teacher_hash


def control_diagnostics(output, rows, coco, dataset, archive, original, reference_hash, source, order):
    """Evaluate only the new diagnostics on the existing weights, without fitting any model."""
    csv_path = baseline.prepare_run(
        output, rows, dataset, extra_sources=EXTRA_SOURCES, depth_source=source, kpt_order=order,
        reference_lock_sha256=reference_hash, control_commit=CONTROL_REVISION,
        control_test_sha256=baseline.digest(archive / "test_results.csv"),
    )
    results_path = output / "test_results.csv"
    if not results_path.is_file():
        print(f"Measuring length bands on the saved imported {source}/{order} weights", flush=True)
        lock = baseline.read_json(archive / "selection_lock.json")
        measured = []
        for old in original:
            entry = lock["selected"][old["seed"]]
            new = evaluate_ckpt(str(archive / entry["evaluation_weights"]), str(csv_path), str(coco),
                                split="test", final_breakdown=True, geometry_breakdown=True)
            # Preserve the archived common metrics after confirming evaluation parity.
            if (json.loads(old["light_cm"]) != new["light_cm"]
                    or int(old["point_angle_count"]) != new["point_angle_count"]
                    or any(not isclose(float(old[key]), new[key], abs_tol=1e-5) for key in baseline.METRICS)):
                raise ValueError(f"The imported test metrics differ for seed {old['seed']}")
            measured.append({**new, **old})
        temporary = results_path.with_suffix(".tmp")
        temporary.write_bytes(baseline.csv_data(measured))
        temporary.replace(results_path)
    return baseline.read_rows(results_path)


def report_comparison(output, condition, results, reference_hash, *, metrics=METRICS):
    control = {row["seed"]: row for row in results[CONTROL]}
    paired, models = [], {}
    for profile, records in results.items():
        by_metric = {key: [] for key in metrics}
        for row in records:
            entry = dict(condition=condition, profile=profile, seed=row["seed"], selected_epoch=row["selected_epoch"],
                         control_epoch=control[row["seed"]]["selected_epoch"])
            for metric in metrics:
                value, prior = row.get(metric), control[row["seed"]].get(metric)
                effect = float(value) - float(prior) if value and prior else None
                entry[metric] = float(value) if value else None
                entry[f"delta_{metric}"] = effect
                by_metric[metric].append((entry[metric], effect))
            paired.append(entry)
        models[profile] = {
            "selected_epochs": {row["seed"]: int(row["selected_epoch"]) for row in records},
            "mean": {key: mean(value for value, _ in values) for key, values in by_metric.items()
                     if all(value is not None for value, _ in values)},
            "paired_delta_mean": {key: mean(delta for _, delta in values) for key, values in by_metric.items()
                                  if all(delta is not None for _, delta in values)},
            "paired_delta_sd": {key: stdev(delta for _, delta in values) for key, values in by_metric.items()
                                if len(values) > 1 and all(delta is not None for _, delta in values)},
        }
    (output / "comparison.csv").write_bytes(baseline.csv_data(paired))
    baseline.write_json(output / "comparison.json", dict(
        control=CONTROL, control_commit=CONTROL_REVISION, dataset_id=baseline.DATASET_ID,
        condition=condition, seeds=baseline.SEEDS, test_images=baseline.SPLIT_SIZES["test"],
        reference_lock_sha256=reference_hash, delta="profile_minus_control", profiles=models,
    ))


def run_condition(condition, profiles, rows, coco, dataset, control, reference, reference_hash, teacher_hash):
    output = OUTPUT / condition.replace("/", "_")
    source, order = condition.split("/")
    archive, original = control
    results = {CONTROL: control_diagnostics(output / CONTROL, rows, coco, dataset,
                                            archive, original, reference_hash, source, order)}
    for profile, weights in PROFILES.items():
        folder = output / profile
        if profile not in profiles and not (folder / "test_summary.json").is_file():
            continue
        csv_path = baseline.prepare_run(
            folder, rows, dataset, extra_sources=EXTRA_SOURCES, depth_source=source, kpt_order=order,
            geometry_weights=weights, control_commit=CONTROL_REVISION, reference_lock_sha256=reference_hash,
            teacher_coverage_sha256=teacher_hash if source == "pseudo" else None,
        )
        if not (folder / "test_summary.json").is_file():
            print(f"Training {profile} | {condition}", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=source, kpt_order=order,
                                             geometry_weights=weights) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, geometry_breakdown=True)
        else:
            print(f"Reusing completed {profile} | {condition}", flush=True)
        lock = baseline.read_json(folder / "selection_lock.json")
        if lock["imported_reference_lock_sha256"] != reference_hash:
            raise ValueError(f"Saved weights use a different selection reference for {profile}")
        results[profile] = baseline.checked_test_results(folder, condition, lock)
        report_comparison(output, condition, results, reference_hash)


def selected(options, values, parser, flag):
    choices = set(values or ("all",))
    if "all" in choices and len(choices) > 1:
        parser.error(f"Use {flag} all on its own or list individual choices")
    return tuple(option for option in options if "all" in choices or option in choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--profile", nargs="+", action="extend", choices=(*PROFILES, "all"),
                        help="Select one or more auxiliary losses (default: all three)")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Select one or more conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Verify inputs and saved controls without training")
    args = parser.parse_args()
    profiles = selected(PROFILES, args.profile, parser, "--profile")
    conditions = selected(baseline.CONDITIONS, args.condition, parser, "--condition")
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    controls, reference, reference_hash, grid_rows, teacher_hash = checked_controls(rows, dataset, conditions)
    if args.verify:
        print(json.dumps(dict(dataset=dataset, profiles={p: PROFILES[p] for p in profiles},
                              conditions=conditions, new_runs=len(profiles) * len(conditions) * len(baseline.SEEDS),
                              reference_lock_sha256=reference_hash, seeds=baseline.SEEDS,
                              teacher_coverage_sha256=teacher_hash,
                              epochs=baseline.EPOCHS, precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
                              cuda_available=torch.cuda.is_available()), indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        for condition in conditions:
            run_condition(condition, profiles, rows if condition == "gt/raw" else grid_rows, coco, dataset,
                          controls[condition], reference, reference_hash, teacher_hash)


if __name__ == "__main__":
    main()
