
"""Test whether an 8-by-4 spatial feature grid improves the main-only four-point head."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import torch

import angle_four_point as four
import final_baseline as baseline


OUTPUT = baseline.ROOT / ".local/angle_spatial_grid_main_only_v1"
PROFILE = "spatial-grid"
MODEL_OPTIONS = {**four.MODEL_OPTIONS, "keypoint_grid": True}
EXTRA_SOURCES = (*four.EXTRA_SOURCES, "angle_spatial_grid.py")


def run_condition(condition, rows, coco, dataset, control, reference, reference_hash, teacher_hash):
    source, order = condition.split("/")
    output = OUTPUT / condition.replace("/", "_")
    archive, original = control
    control_rows = four.control_diagnostics(output / four.CONTROL, rows, coco, dataset,
                                            archive, original, reference_hash, source, order)
    folder = output / PROFILE
    csv_path = baseline.prepare_run(
        folder, rows, dataset, extra_sources=EXTRA_SOURCES, depth_source=source, kpt_order=order,
        model_options=MODEL_OPTIONS, control_commit=four.CONTROL_REVISION,
        control_selection_sha256=baseline.digest(archive / "selection_lock.json"),
        reference_lock_sha256=reference_hash, teacher_coverage_sha256=teacher_hash if source == "pseudo" else None,
    )
    if not (folder / "test_summary.json").is_file():
        print(f"Training {PROFILE} | {condition}", flush=True)
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder, depth_source=source,
                                         kpt_order=order, model_options=MODEL_OPTIONS) for seed in baseline.SEEDS}
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=reference_hash, geometry_breakdown=True)
    else:
        print(f"Reusing completed {PROFILE} | {condition}", flush=True)
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock.get("imported_reference_lock_sha256") != reference_hash:
        raise ValueError(f"Saved {PROFILE} uses a different selection reference for {condition}")
    results = {four.CONTROL: control_rows, PROFILE: baseline.checked_test_results(folder, condition, lock)}
    four.report_comparison(output, condition, results, reference_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"),
                        help="Select one or more conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Verify the fixed split and matched controls")
    args = parser.parse_args()
    conditions = four.selected(baseline.CONDITIONS, args.condition, parser, "--condition")
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    controls, reference, reference_hash, teacher_rows, teacher_hash = four.checked_controls(rows, dataset, conditions)
    if args.verify:
        print(json.dumps(dict(dataset=dataset, conditions=conditions, comparison="main-only",
                              model_options=MODEL_OPTIONS, new_runs=len(conditions) * len(baseline.SEEDS),
                              reference_lock_sha256=reference_hash, seeds=baseline.SEEDS, epochs=baseline.EPOCHS,
                              precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
                              teacher_coverage_sha256=teacher_hash, cuda_available=torch.cuda.is_available()),
                         indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        for condition in conditions:
            run_condition(condition, teacher_rows if condition.startswith("pseudo/") else rows,
                          coco, dataset, controls[condition], reference, reference_hash, teacher_hash)


if __name__ == "__main__":
    main()
