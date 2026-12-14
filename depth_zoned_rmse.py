"""Add the V19 zoned RMSE term to matched main-only training."""
import argparse
import json
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from aux_ablation import teacher_manifest
import final_baseline as baseline
from depth_missing_mask import CONDITION, DEPTH_MASK, MODEL_OPTIONS, check_control, write_comparison
from zoned_depth_loss import DEPTH_BANDS, RMSE_EPSILON_M


EXPERIMENT = "depth_zoned_rmse_v1"
CORRECTED_CONTROL = "depth_missing_mask_v1/gt_raw"
CONTROL_REVISION = "a1d3e3a3cd0dd8c5e353ee897227be78045bdb70"
DEPTH_ZONES_WEIGHT = 0.25
BANDS_M = [list(bounds) for bounds in DEPTH_BANDS]
SOURCES = ("aux_ablation.py", "depth_missing_mask.py", "depth_zoned_rmse.py", "zoned_depth_loss.py")


def control_source(name):
    if name in {"aux_ablation.py", "depth_missing_mask.py", "train_v3.py", "final_baseline.py"}:
        # These files gained opt-in loss, input path, or reporting options in this branch.
        return subprocess.check_output(["git", "show", f"{CONTROL_REVISION}:{name}"], cwd=baseline.ROOT)
    return (baseline.ROOT / name).read_bytes()


def control_run_for(condition):
    if condition == CONDITION:
        return CORRECTED_CONTROL
    slug = condition.replace("/", "_")
    if condition.startswith("pseudo/"):
        return f"auxiliary_task_ablation_v1/main-only/{slug}"
    return f"{EXPERIMENT}/{slug}/main_only_control"


def train_arm(output, rows, coco, dataset, condition, reference, reference_hash, teacher_hash, *,
              zones_weight=0.0, control_hash=None):
    source, order = condition.split("/")
    options = dict(depth_source=source, kpt_order=order, model_options=MODEL_OPTIONS)
    treatment = {}
    if zones_weight:
        treatment = dict(depth_bands_m=BANDS_M, depth_zones_weight=zones_weight,
                         rmse_epsilon_m=RMSE_EPSILON_M, control_selection_sha256=control_hash)
    csv_path = baseline.prepare_run(
        output, rows, dataset, extra_sources=SOURCES, **options, reference_lock_sha256=reference_hash,
        depth_mask=DEPTH_MASK, teacher_coverage_sha256=teacher_hash, **treatment,
    )
    if not (output / "test_summary.json").is_file():
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=output, **options,
                                         depth_zones_weight=zones_weight) for seed in baseline.SEEDS}
        baseline.finalize(runs, csv_path, coco, output_root=output, reference=reference,
                          reference_hash=reference_hash, model_options=MODEL_OPTIONS)
    selection = output / "selection_lock.json"
    lock = baseline.read_json(selection)
    if lock["imported_reference_lock_sha256"] != reference_hash:
        raise ValueError(f"The run used a different validation reference: {output}")
    return baseline.checked_test_results(output, condition, lock), baseline.digest(selection)


def run_condition(local, rows, coco, dataset, condition, reference, reference_hash, teacher_hash, *, verify):
    control_path = control_run_for(condition)
    output = local / EXPERIMENT / condition.replace("/", "_")
    candidate_done = (output / "test_summary.json").is_file()
    control_done = (local / control_path / "test_summary.json").is_file()
    control = None
    control_hash = None
    if control_done or condition != "gt/canonical":
        saved_control = control_path.startswith("auxiliary_task_ablation_v1/")
        control, saved_reference, saved_hash, control_hash = check_control(
            local, rows, dataset, condition=condition, control_run=control_path, teacher_hash=teacher_hash,
            depth_mask=None if saved_control else DEPTH_MASK,
            source_reader=None if condition == "gt/canonical" else control_source,
        )
        if saved_reference != reference or saved_hash != reference_hash:
            raise ValueError(f"The control for {condition} uses a different validation reference")
    print(json.dumps(dict(
        condition=condition, dataset_id=baseline.DATASET_ID, control=control_path, reuse_control=control is not None,
        depth_bands_m=BANDS_M, depth_zones_weight=DEPTH_ZONES_WEIGHT, model_options=MODEL_OPTIONS,
        seeds=baseline.SEEDS, epochs=baseline.EPOCHS, precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
        candidate_completed=candidate_done, new_seed_runs_upper_bound=len(baseline.SEEDS) *
        (int(not candidate_done) + int(control is None)), cuda_available=torch.cuda.is_available(),
        output=str(output)), ensure_ascii=False), flush=True)
    if verify:
        return
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        if control is None:
            control, control_hash = train_arm(local / control_path, rows, coco, dataset, condition,
                                              reference, reference_hash, teacher_hash)
        results, _ = train_arm(output, rows, coco, dataset, condition, reference, reference_hash, teacher_hash,
                               zones_weight=DEPTH_ZONES_WEIGHT, control_hash=control_hash)
        write_comparison(output, control, results, reference_hash, control_hash,
                         control_run=control_path, treatment="zoned_rmse", condition=condition)
        print(f"Paired results: {output / 'comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Training supervision (default: gt/raw)")
    parser.add_argument("--verify", action="store_true", help="Check data and paired controls without training")
    args = parser.parse_args()
    requested = args.condition or [CONDITION]
    conditions = [c for c in baseline.CONDITIONS if "all" in requested or c in requested]
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workspace = args.workspace.resolve()
    local = workspace / ".local"
    data = args.data_root or workspace / "data"
    if args.data_root is None and not data.is_dir():
        data = workspace.parent / "SparseCompletion_data"
    rows, coco, dataset = baseline.final_inputs(data.resolve())
    _, reference, reference_hash, _ = check_control(
        local, rows, dataset, control_run=CORRECTED_CONTROL, depth_mask=DEPTH_MASK, source_reader=control_source,
    )
    teachers = (teacher_manifest(rows, grid=local / baseline.GRID.name)
                if any(c.startswith("pseudo/") for c in conditions) else None)
    for condition in conditions:
        train_rows, teacher_hash = teachers if condition.startswith("pseudo/") else (rows, None)
        run_condition(local, train_rows, coco, dataset, condition, reference, reference_hash, teacher_hash,
                      verify=args.verify)


if __name__ == "__main__":
    main()
