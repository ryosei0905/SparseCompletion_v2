"""Compare each main-only condition against doubled weights for 2–5 m depth targets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import torch

import final_baseline as baseline
from aux_ablation import COMPARISON_METRICS, OUTPUT as AUX_OUTPUT, VARIANTS, teacher_manifest


MODEL_OPTIONS = VARIANTS["main-only"]
NEAR_RANGE = (2.0, 5.0, 2.0)
OUTPUT = baseline.ROOT / ".local/depth_near_range_v1"


def matched_control(condition, rows, dataset, reference_hash, teacher_hash, *, archive=AUX_OUTPUT):
    folder = archive / "main-only" / condition.replace("/", "_")
    source, order = condition.split("/")
    protocol = baseline.read_json(folder / "protocol.json")
    expected = dict(
        dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
        precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
        effective_csv_sha256=sha256(baseline.csv_data(rows)).hexdigest(),
        torch_version=str(torch.__version__), depth_source=source, kpt_order=order,
        model_options=MODEL_OPTIONS, reference_lock_sha256=reference_hash,
        teacher_coverage_sha256=teacher_hash,
    )
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError(f"The saved main-only {condition} control does not match the comparison")
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock.get("imported_reference_lock_sha256") != reference_hash:
        raise ValueError(f"The main-only {condition} control used a different validation reference")
    return folder, baseline.checked_test_results(folder, condition, lock), lock


def control_with_entrance(output, folder, rows, lock, csv_path, coco):
    """Measure entrance distance for the saved control, keeping its archived benchmark scores."""
    cache = output / "control_entrance.json"
    if cache.is_file():
        diagnostics = baseline.read_json(cache)
    else:
        diagnostics = {}
        for row in rows:
            seed = str(row["seed"])
            weight = folder / lock["selected"][seed]["evaluation_weights"]
            result = baseline.evaluate_ckpt(str(weight), str(csv_path), str(coco), split="test",
                                            model_options=MODEL_OPTIONS, entrance_breakdown=True)
            diagnostics[seed] = {key: value for key, value in result.items() if key.startswith("entrance_")}
        baseline.write_json(cache, diagnostics)
    return [{**row, **diagnostics[str(row["seed"])]} for row in rows]


def write_comparison(output, condition, control_rows, experiment_rows, reference_hash,
                     *, profile, control_profile="uniform"):
    write_paired_comparison(output, condition, {control_profile: control_rows, profile: experiment_rows},
                            reference_hash, control_profile=control_profile)


def write_paired_comparison(output, condition, groups, reference_hash, *, control_profile):
    detail_keys = tuple(dict.fromkeys(key for rows in groups.values() for row in rows
                                      for key in row if key.startswith(("entrance_", "angle_", "direct_angle_"))))
    metrics = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE", "mean_iou", *detail_keys)
    control_by_seed = {str(row["seed"]): row for row in groups[control_profile]}
    records, summary = [], {}
    for name, rows in groups.items():
        for row in rows:
            seed = str(row["seed"])
            record = {"profile": name, "condition": condition, "seed": seed,
                      "selected_epoch": int(row["selected_epoch"])}
            for key in metrics:
                value = float(row[key]) if row.get(key) not in ("", None) else None
                prior = control_by_seed[seed].get(key)
                record[key] = value
                record[f"delta_{key}"] = value - float(prior) if value is not None and prior not in ("", None) else None
            records.append(record)
        group = records[-len(rows):]
        summary[name] = {
            "selected_epochs": {row["seed"]: row["selected_epoch"] for row in group},
            "mean": {key: mean(row[key] for row in group)
                     for key in metrics if all(row[key] is not None for row in group)},
            "paired_delta_mean": {key: mean(row[f"delta_{key}"] for row in group)
                                  for key in metrics if all(row[f"delta_{key}"] is not None for row in group)},
            "paired_delta_sd": {key: stdev(row[f"delta_{key}"] for row in group)
                                for key in metrics if all(row[f"delta_{key}"] is not None for row in group)},
        }
    outfile = output / "comparison.csv"
    temporary = outfile.with_suffix(".tmp")
    temporary.write_bytes(baseline.csv_data(records))
    temporary.replace(outfile)
    baseline.write_json(output / "comparison.json", {
        "dataset_id": baseline.DATASET_ID, "test_images": baseline.SPLIT_SIZES["test"],
        "condition": condition, "reference_lock_sha256": reference_hash,
        "seeds": list(baseline.SEEDS), "delta": f"profile_minus_{control_profile}", "profiles": summary,
    })
    print(f"Comparison saved: {outfile}", flush=True)


def run(condition, rows, coco, dataset, control, reference, reference_hash, teacher_hash,
        *, output_root, profile, loss_options, extra_sources):
    source, order = condition.split("/")
    output = output_root / condition.replace("/", "_")
    folder = output / profile
    control_folder, control_rows, control_lock = control
    csv_path = baseline.prepare_run(
        folder, rows, dataset,
        extra_sources=("aux_ablation.py", "depth_near_range.py", "entrance_depth.py", *extra_sources),
        depth_source=source, kpt_order=order, model_options=MODEL_OPTIONS,
        reference_lock_sha256=reference_hash, **loss_options,
        teacher_coverage_sha256=teacher_hash,
        control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
        control_test_sha256=baseline.digest(control_folder / "test_results.csv"),
    )
    if (folder / "test_summary.json").is_file():
        print(f"Reusing completed {profile} | {condition}", flush=True)
    else:
        print(f"Training {profile} | {condition}", flush=True)
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                         depth_source=source, kpt_order=order,
                                         model_options=MODEL_OPTIONS, **loss_options)
                for seed in baseline.SEEDS}
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=reference_hash, model_options=MODEL_OPTIONS,
                          entrance_breakdown=True)
    lock = baseline.read_json(folder / "selection_lock.json")
    trained = baseline.checked_test_results(folder, condition, lock)
    uniform = control_with_entrance(output, control_folder, control_rows, control_lock, csv_path, coco)
    write_comparison(output, condition, uniform, trained, reference_hash, profile=profile)


def main(*, output_root=OUTPUT, profile="near-2x", loss_options=None, extra_sources=(), description=__doc__):
    if loss_options is None:
        loss_options = {"near_depth_range": list(NEAR_RANGE)}
    parser = argparse.ArgumentParser(description=description)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Select one or more conditions (default: all)")
    parser.add_argument("--verify", action="store_true", help="Verify inputs and saved controls without training")
    args = parser.parse_args()
    requested = set(args.condition or ("all",))
    if "all" in requested and len(requested) > 1:
        parser.error("Use --condition all on its own or list individual choices")
    conditions = tuple(c for c in baseline.CONDITIONS if "all" in requested or c in requested)
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    _, reference, reference_hash = baseline.saved_baseline(dataset)
    inputs = {"gt": (rows, None)}
    if any(c.startswith("pseudo/") for c in conditions):
        inputs["pseudo"] = teacher_manifest(rows)
    controls = {}
    for condition in conditions:
        run_rows, teacher_hash = inputs[condition.split("/")[0]]
        controls[condition] = matched_control(condition, run_rows, dataset, reference_hash, teacher_hash)
    if args.verify:
        print(json.dumps({
            "dataset": dataset, "conditions": conditions, "profile": profile, **loss_options,
            "model_options": MODEL_OPTIONS, "control_epochs": {
                c: {row["seed"]: row["selected_epoch"] for row in controls[c][1]} for c in conditions},
            "new_runs": len(conditions) * len(baseline.SEEDS),
            "reference_lock_sha256": reference_hash, "seeds": baseline.SEEDS,
            "epochs": baseline.EPOCHS, "precision": "FP32", "batch_size": baseline.BASE_CFG["batch_size"],
            "cuda_available": torch.cuda.is_available(),
        }, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output_root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output_root / "run.lock"), timeout=0):
        for condition in conditions:
            run_rows, teacher_hash = inputs[condition.split("/")[0]]
            run(condition, run_rows, coco, dataset, controls[condition], reference, reference_hash, teacher_hash,
                output_root=output_root, profile=profile, loss_options=loss_options, extra_sources=extra_sources)


if __name__ == "__main__":
    main()
