"""Compare auxiliary midpoint and angle losses on the imported GT/raw model."""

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
CONDITION = "gt/raw"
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


def checked_control(rows, dataset):
    original, reference, ref_hash = baseline.saved_baseline(dataset)
    protocol = baseline.read_json(baseline.RESULTS / "protocol.json")
    if (protocol["effective_csv_sha256"] != sha256(baseline.csv_data(rows)).hexdigest()
            or protocol["torch_version"] != str(torch.__version__)):
        raise ValueError("The GT/raw comparison requires the original data and PyTorch version")
    return original, reference, ref_hash


def control_diagnostics(rows, coco, dataset, original, reference_hash):
    """Evaluate only the new diagnostics on the existing weights, without fitting any model."""
    output = OUTPUT / CONTROL
    archive = baseline.RESULTS
    csv_path = baseline.prepare_run(
        output, rows, dataset, extra_sources=EXTRA_SOURCES, depth_source="gt", kpt_order="raw",
        reference_lock_sha256=reference_hash, control_commit=CONTROL_REVISION,
        control_test_sha256=baseline.digest(archive / "test_results.csv"),
    )
    results_path = output / "test_results.csv"
    if not results_path.is_file():
        print("Measuring length bands on the saved imported GT/raw weights", flush=True)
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


def report_comparison(results, reference_hash):
    control = {row["seed"]: row for row in results[CONTROL]}
    paired, models = [], {}
    for profile, records in results.items():
        by_metric = {key: [] for key in METRICS}
        for row in records:
            entry = dict(profile=profile, seed=row["seed"], selected_epoch=row["selected_epoch"],
                         control_epoch=control[row["seed"]]["selected_epoch"])
            for metric in METRICS:
                value, prior = row[metric], control[row["seed"]][metric]
                effect = float(value) - float(prior) if value and prior else None
                entry[metric] = float(value) if value else None
                entry[f"delta_{metric}"] = effect
                if effect is not None:
                    by_metric[metric].append((float(value), effect))
            paired.append(entry)
        models[profile] = {
            "selected_epochs": {row["seed"]: int(row["selected_epoch"]) for row in records},
            "mean": {key: mean(value for value, _ in values) for key, values in by_metric.items() if values},
            "paired_delta_mean": {key: mean(delta for _, delta in values)
                                  for key, values in by_metric.items() if values},
            "paired_delta_sd": {key: stdev(delta for _, delta in values)
                                for key, values in by_metric.items() if len(values) > 1},
        }
    (OUTPUT / "comparison.csv").write_bytes(baseline.csv_data(paired))
    baseline.write_json(OUTPUT / "comparison.json", dict(
        control=CONTROL, control_commit=CONTROL_REVISION, dataset_id=baseline.DATASET_ID,
        condition=CONDITION, seeds=baseline.SEEDS, test_images=baseline.SPLIT_SIZES["test"],
        reference_lock_sha256=reference_hash, delta="profile_minus_control", profiles=models,
    ))


def run_grid(profiles, rows, coco, dataset, original, reference, reference_hash):
    results = {CONTROL: control_diagnostics(rows, coco, dataset, original, reference_hash)}
    for profile, weights in PROFILES.items():
        folder = OUTPUT / profile
        if profile not in profiles and not (folder / "test_summary.json").is_file():
            continue
        csv_path = baseline.prepare_run(
            folder, rows, dataset, extra_sources=EXTRA_SOURCES, depth_source="gt", kpt_order="raw",
            geometry_weights=weights, control_commit=CONTROL_REVISION, reference_lock_sha256=reference_hash,
        )
        if not (folder / "test_summary.json").is_file():
            print(f"Training {profile} | {CONDITION}", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             geometry_weights=weights) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, geometry_breakdown=True)
        else:
            print(f"Reusing completed {profile} | {CONDITION}", flush=True)
        lock = baseline.read_json(folder / "selection_lock.json")
        if lock["imported_reference_lock_sha256"] != reference_hash:
            raise ValueError(f"Saved weights use a different selection reference for {profile}")
        results[profile] = baseline.checked_test_results(folder, CONDITION, lock)
        report_comparison(results, reference_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--profile", nargs="+", action="extend", choices=(*PROFILES, "all"),
                        help="Select one or more auxiliary losses (default: all three)")
    parser.add_argument("--verify", action="store_true", help="Verify inputs and saved controls without training")
    args = parser.parse_args()
    choices = set(args.profile or ("all",))
    if "all" in choices and len(choices) > 1:
        parser.error("Use --profile all on its own or list individual profiles")
    profiles = tuple(profile for profile in PROFILES if "all" in choices or profile in choices)
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    original, reference, reference_hash = checked_control(rows, dataset)
    if args.verify:
        print(json.dumps(dict(dataset=dataset, profiles={p: PROFILES[p] for p in profiles},
                              condition=CONDITION, new_runs=len(profiles) * len(baseline.SEEDS),
                              reference_lock_sha256=reference_hash, seeds=baseline.SEEDS,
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
        run_grid(profiles, rows, coco, dataset, original, reference, reference_hash)


if __name__ == "__main__":
    main()
