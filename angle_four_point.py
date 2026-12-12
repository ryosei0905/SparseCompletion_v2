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


OUTPUT = baseline.ROOT / ".local/angle_four_point_main_only_v1"
CONTROL = "four-point-only"
CONTROL_REVISION = "5491934"
CONTROL_ROOT = baseline.ROOT / ".local/auxiliary_task_ablation_v1/main-only"
MODEL_OPTIONS = {"predict_bbox": False, "predict_height": False}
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


def checked_controls(rows, dataset, conditions, *, local=None):
    local = local or baseline.ROOT / ".local"
    _, reference, ref_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    grid = local / baseline.GRID.name
    use_pseudo = any(condition.startswith("pseudo/") for condition in conditions)
    teacher_rows, teacher_hash = [], None
    if use_pseudo:
        teacher_rows = [dict(row, teacher_path=str(grid / "teachers" / (row["frame_id"] + ".npy"))
                             if row["split"] == "train" else "") for row in rows]
        path = grid / "teacher_coverage.json"
        coverage = baseline.read_json(path)
        expected_frames = {r["frame_id"] for r in rows if r["split"] == "train"}
        labels = set(coverage["labels_sha256"])
        skipped = set(coverage["skipped_insufficient_sensor_depth"])
        if labels & skipped or (labels | skipped) != expected_frames:
            raise ValueError("Imported teacher coverage differs from the training split")
        baseline.verify_teachers(teacher_rows, Path(coverage["snapshot"]), grid=grid)
        teacher_hash = baseline.digest(path)

    controls = {}
    for condition in conditions:
        source, order = condition.split("/")
        pseudo = source == "pseudo"
        folder = local / CONTROL_ROOT.relative_to(baseline.ROOT / ".local") / condition.replace("/", "_")
        protocol = baseline.read_json(folder / "protocol.json")
        expected = dict(dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                        precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
                        torch_version=str(torch.__version__), depth_source=source, kpt_order=order,
                        model_options=MODEL_OPTIONS, reference_lock_sha256=ref_hash,
                        teacher_coverage_sha256=teacher_hash if pseudo else None,
                        effective_csv_sha256=sha256(baseline.csv_data(teacher_rows if pseudo else rows)).hexdigest())
        lock = baseline.read_json(folder / "selection_lock.json")
        if (any(protocol.get(key) != value for key, value in expected.items())
                or lock.get("imported_reference_lock_sha256") != ref_hash):
            raise ValueError(f"The main-only {condition} control differs from this training protocol")
        controls[condition] = (folder, baseline.checked_test_results(folder, condition, lock))
    return controls, reference, ref_hash, teacher_rows, teacher_hash


def control_diagnostics(output, rows, coco, dataset, archive, original, reference_hash, source, order):
    """Evaluate only the new diagnostics on the existing weights, without fitting any model."""
    csv_path = baseline.prepare_run(
        output, rows, dataset, extra_sources=EXTRA_SOURCES, depth_source=source, kpt_order=order,
        reference_lock_sha256=reference_hash, control_commit=CONTROL_REVISION,
        control_test_sha256=baseline.digest(archive / "test_results.csv"),
    )
    results_path = output / "test_results.csv"
    if not results_path.is_file():
        print(f"Measuring length bands on the saved main-only {source}/{order} weights", flush=True)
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
                raise ValueError(f"The main-only test metrics differ for seed {old['seed']}")
            measured.append({**new, **old})
        temporary = results_path.with_suffix(".tmp")
        temporary.write_bytes(baseline.csv_data(measured))
        temporary.replace(results_path)
    return baseline.read_rows(results_path)


def report_comparison(output, condition, results, reference_hash, *, metrics=METRICS, control_profile=CONTROL):
    control = {row["seed"]: row for row in results[control_profile]}
    paired, models = [], {}
    for profile, records in results.items():
        by_metric = {key: [] for key in metrics}
        for row in records:
            entry = dict(condition=condition, profile=profile, seed=row["seed"], selected_epoch=row["selected_epoch"],
                         control_epoch=control[row["seed"]]["selected_epoch"])
            for metric in metrics:
                value, prior = row.get(metric), control[row["seed"]].get(metric)
                entry[metric] = float(value) if value not in (None, "") else None
                effect = entry[metric] - float(prior) if entry[metric] is not None and prior not in (None, "") else None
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
        control=control_profile, control_commit=CONTROL_REVISION, dataset_id=baseline.DATASET_ID,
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
            geometry_weights=weights, model_options=MODEL_OPTIONS, control_commit=CONTROL_REVISION, reference_lock_sha256=reference_hash,
            teacher_coverage_sha256=teacher_hash if source == "pseudo" else None,
        )
        if not (folder / "test_summary.json").is_file():
            print(f"Training {profile} | {condition}", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=source, kpt_order=order,
                                             geometry_weights=weights, model_options=MODEL_OPTIONS) for seed in baseline.SEEDS}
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
                              conditions=conditions, model_options=MODEL_OPTIONS, new_runs=len(profiles) * len(conditions) * len(baseline.SEEDS),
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
            run_condition(condition, profiles, grid_rows if condition.startswith("pseudo/") else rows, coco, dataset,
                          controls[condition], reference, reference_hash, teacher_hash)


if __name__ == "__main__":
    main()
