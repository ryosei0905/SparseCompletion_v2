"""Train two-midpoint, direct-angle, and combined models without a four-point output."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import torch

import angle_four_point as four
import final_baseline as baseline


OUTPUT = baseline.ROOT / ".local/angle_native_geometry_main_only_v1"
CONDITIONS = ("gt/raw", "pseudo/raw")
PARENT_PROFILE = "four-point-plus-angle"
SOURCES = (*four.EXTRA_SOURCES, "angle_native.py")
PRIMARY_BANDS = tuple(f"primary_angle_{band}_{metric}" for band, _, _ in four.ANGLE_LENGTH_BANDS
                      for metric in ("count", "invalid_predictions", "mae_deg", "p90_deg"))
METRICS = ("primary_angle_mae_deg", "primary_angle_nonshort_mae_deg", *PRIMARY_BANDS,
           *four.METRICS, "direct_angle_mae_deg", "direct_angle_nonshort_mae_deg",
           *(f"direct_{k.removeprefix('primary_')}" for k in PRIMARY_BANDS))


def comparable_rows(rows, profile):
    direct = profile == "angle"
    angle = "direct_angle" if direct else "point_angle"
    bands = "direct_angle" if direct else "angle"
    return [
        dict(row, primary_angle_mae_deg=row[f"{angle}_mae_deg"],
             primary_angle_nonshort_mae_deg=row[f"{angle}_nonshort_mae_deg"],
             **{k: row[k.replace("primary_angle", bands)] for k in PRIMARY_BANDS})
        for row in rows
    ]


def saved_parent(condition, dataset, reference_hash, teacher_hash):
    folder = four.OUTPUT / condition.replace("/", "_") / "angle"
    if not (folder / "test_summary.json").is_file():
        return None
    lock = baseline.read_json(folder / "selection_lock.json")
    protocol = baseline.read_json(folder / "protocol.json")
    expected = dict(dataset=dataset, model_options=four.MODEL_OPTIONS, geometry_weights=four.PROFILES["angle"], reference_lock_sha256=reference_hash,
                    teacher_coverage_sha256=teacher_hash if condition.startswith("pseudo/") else None,
                    epochs=baseline.EPOCHS, seeds=list(baseline.SEEDS), precision="FP32",
                    batch_size=baseline.BASE_CFG["batch_size"], torch_version=str(torch.__version__))
    if (any(protocol.get(k) != v for k, v in expected.items())
            or lock["imported_reference_lock_sha256"] != reference_hash):
        raise ValueError(f"Saved four-point angle results use a different protocol for {condition}")
    return baseline.checked_test_results(folder, condition, lock)


def run_condition(condition, profiles, rows, coco, dataset, control, reference, reference_hash, teacher_hash):
    output = OUTPUT / condition.replace("/", "_")
    source, order = condition.split("/")
    archive, original = control
    control_rows = four.control_diagnostics(output / four.CONTROL, rows, coco, dataset,
                                            archive, original, reference_hash, source, order)
    results = {four.CONTROL: comparable_rows(control_rows, four.CONTROL)}
    parent = saved_parent(condition, dataset, reference_hash, teacher_hash)
    if parent is not None:
        results[PARENT_PROFILE] = comparable_rows(parent, PARENT_PROFILE)
    for profile, weights in four.PROFILES.items():
        folder = output / profile
        finished = (folder / "test_summary.json").is_file()
        if profile not in profiles and not finished:
            continue
        csv_path = baseline.prepare_run(
            folder, rows, dataset, extra_sources=SOURCES, depth_source=source, kpt_order=order,
            geometry_representation=profile, geometry_weights=weights,
            model_options=four.MODEL_OPTIONS, control_commit=four.CONTROL_REVISION,
            reference_lock_sha256=reference_hash, teacher_coverage_sha256=teacher_hash if source == "pseudo" else None,
        )
        if finished:
            print(f"Reusing completed {profile} | {condition}", flush=True)
        else:
            print(f"Training {profile} | {condition}", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=source, kpt_order=order, geometry_weights=weights,
                                             geometry_representation=profile, model_options=four.MODEL_OPTIONS) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, geometry_breakdown=True,
                              geometry_representation=profile)
        lock = baseline.read_json(folder / "selection_lock.json")
        if (lock["imported_reference_lock_sha256"] != reference_hash
                or lock["selection_angle_metric"] != baseline.selection_metrics(profile)[0]):
            raise ValueError(f"Saved weights use a different selection protocol for {profile} | {condition}")
        results[profile] = comparable_rows(baseline.checked_test_results(folder, condition, lock), profile)
        four.report_comparison(output, condition, results, reference_hash, metrics=METRICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--profile", nargs="+", action="extend", choices=(*four.PROFILES, "all"),
                        help="Select geometry outputs (default: all three)")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower, choices=(*CONDITIONS, "all"),
                        help="Select depth supervision (default: both)")
    parser.add_argument("--verify", action="store_true", help="Verify inputs and controls without training")
    args = parser.parse_args()
    profiles = four.selected(four.PROFILES, args.profile, parser, "--profile")
    conditions = four.selected(CONDITIONS, args.condition, parser, "--condition")
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    controls, reference, reference_hash, grid_rows, teacher_hash = four.checked_controls(rows, dataset, conditions)
    if args.verify:
        parent = [condition for condition in conditions if saved_parent(condition, dataset, reference_hash, teacher_hash)]
        print(json.dumps(dict(dataset=dataset, profiles={p: four.PROFILES[p] for p in profiles},
                              conditions=conditions, model_options=four.MODEL_OPTIONS, new_runs=len(profiles) * len(conditions) * len(baseline.SEEDS),
                              saved_four_point_angle_controls=parent, seeds=baseline.SEEDS, epochs=baseline.EPOCHS,
                              precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
                              teacher_coverage_sha256=teacher_hash, cuda_available=torch.cuda.is_available()), indent=2))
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
