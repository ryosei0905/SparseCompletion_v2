"""Compare depth-first and joint initialization on the fixed final GT/raw split."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import torch

import final_baseline as baseline
from depth_near_range import MODEL_OPTIONS, control_with_entrance, matched_control, write_comparison


CONDITION = "gt/raw"
START_EPOCH = {"depth-first": 5, "joint-from-start": 0}  # zero-based in train_v3


def check_training_record(folder, csv_path, coco, start_epoch):
    """Check the actual configuration and active losses logged at every epoch."""
    ignored = {"csv_path", "coco_json", "ckpt_dir", "log_dir"}
    common = {k: v for k, v in baseline.BASE_CFG.items() if k not in ignored}
    cfg = {**common, "epochs": baseline.EPOCHS, "depth_source": "gt", "kpt_order": "raw",
           "model_options": MODEL_OPTIONS, "detection_start_epoch": start_epoch}
    inputs = {"csv_path": baseline.digest(csv_path), "coco_json": baseline.digest(coco)}
    name = baseline.run_name(cfg)
    for seed in baseline.SEEDS:
        seed_folder = folder / f"seed_{seed}"
        record = baseline.read_json(seed_folder / f"{name}_config.json")
        logged_cfg = {k: v for k, v in record["config"].items() if k not in ignored}
        recorded_inputs = {key: record["data_sha256"].get(record["config"][key]) for key in inputs}
        if logged_cfg != {**cfg, "seed": seed} or inputs != recorded_inputs:
            raise ValueError(f"Training configuration differs from the comparison: {seed_folder}")
        activations = [(int(row["epoch"]), int(row["det_active"]))
                       for row in baseline.read_rows(seed_folder / f"{name}.csv")]
        expected = [(i, int(i >= start_epoch)) for i in range(baseline.EPOCHS)]
        if activations != expected:
            raise ValueError(f"Training log does not match the complete loss schedule: {seed_folder}")


def write_validation_curves(output, folders, reference):
    rows = []
    for profile, folder in folders.items():
        for seed in baseline.SEEDS:
            for row in baseline.read_json(folder / f"seed_{seed}/validation.json"):
                epoch = row["epoch"]
                metrics = row["validation"]
                rows.append({"profile": profile, "seed": seed, "epoch": epoch,
                             "joint_losses_active": int(epoch > START_EPOCH[profile]),
                             "selection_score": baseline.score(metrics, reference),
                             **{k: metrics[k] for k in baseline.METRICS}})
    temporary = output / "validation_curve.tmp"
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output / "validation_curve.csv")


def compare(output, rows, coco, dataset, control, reference, reference_hash):
    control_folder, original, control_lock = control
    profile = "joint-from-start"
    folder = output / profile
    start_epoch = START_EPOCH[profile]
    csv_path = baseline.prepare_run(
        folder, rows, dataset,
        extra_sources=("aux_ablation.py", "depth_near_range.py", "entrance_depth.py", "pipeline_schedule.py"),
        depth_source="gt", kpt_order="raw", model_options=MODEL_OPTIONS,
        detection_start_epoch=start_epoch, control_detection_start_epoch=START_EPOCH["depth-first"],
        reference_lock_sha256=reference_hash,
        control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
        control_test_sha256=baseline.digest(control_folder / "test_results.csv"),
    )
    completed = (folder / "test_summary.json").is_file()
    if completed:
        print(f"Reusing completed {profile} | {CONDITION}", flush=True)
    else:
        print(f"Training {profile} | {CONDITION}", flush=True)
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                         model_options=MODEL_OPTIONS, detection_start_epoch=start_epoch)
                for seed in baseline.SEEDS}
    check_training_record(folder, csv_path, coco, start_epoch)
    if not completed:
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=reference_hash, model_options=MODEL_OPTIONS, entrance_breakdown=True)
    lock = baseline.read_json(folder / "selection_lock.json")
    experiment = baseline.checked_test_results(folder, CONDITION, lock)
    depth_first = control_with_entrance(output, control_folder, original, control_lock, csv_path, coco)
    write_comparison(output, CONDITION, depth_first, experiment, reference_hash,
                     control_profile="depth-first", experiment_profile=profile)
    write_validation_curves(output, {"depth-first": control_folder, profile: folder}, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT,
                        help="Primary checkout with the shared dataset and saved control")
    parser.add_argument("--data-root", type=Path, help="Path to the shared dataset")
    parser.add_argument("--verify", action="store_true", help="Check the matched control and settings without training")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    local = workspace / ".local"
    default_data = workspace / "data"
    data = args.data_root or (default_data if default_data.is_dir() else workspace.parent / "SparseCompletion_data")
    rows, coco, dataset = baseline.final_inputs(data.resolve())
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    control = matched_control(CONDITION, rows, dataset, reference_hash, None,
                              archive=local / "auxiliary_task_ablation_v1")
    check_training_record(control[0], control[0] / "final_dataset.csv", coco, START_EPOCH["depth-first"])
    output = local / "pipeline_schedule_v1" / "gt_raw"
    if args.verify:
        print(json.dumps({
            "dataset": dataset, "condition": CONDITION, "profiles": list(START_EPOCH),
            "first_joint_epoch": {key: epoch + 1 for key, epoch in START_EPOCH.items()},
            "control_epochs": {r["seed"]: int(r["selected_epoch"]) for r in control[1]},
            "model_options": MODEL_OPTIONS, "seeds": baseline.SEEDS, "new_runs": len(baseline.SEEDS),
            "epochs_per_run": baseline.EPOCHS, "batch_size": baseline.BASE_CFG["batch_size"],
            "precision": "FP32 (TF32 disabled)", "candidates_for_selection": [6, baseline.EPOCHS],
            "reference_lock_sha256": reference_hash, "cuda_available": torch.cuda.is_available(),
            "output": str(output),
        }, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        compare(output, rows, coco, dataset, control, reference, reference_hash)


if __name__ == "__main__":
    main()
