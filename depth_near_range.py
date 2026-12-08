"""Compare main-only GT/raw against a doubled 2–5 m sensor-depth loss."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import torch

import final_baseline as baseline
from aux_ablation import COMPARISON_METRICS, OUTPUT as AUX_OUTPUT, VARIANTS


CONDITION = "gt/raw"
CONTROL = AUX_OUTPUT / "main-only/gt_raw"
MODEL_OPTIONS = VARIANTS["main-only"]
NEAR_RANGE = (2.0, 5.0, 2.0)
OUTPUT = baseline.ROOT / ".local/depth_near_range_v1/gt_raw"


def matched_control(rows, dataset):
    _, reference, reference_hash = baseline.saved_baseline(dataset)
    protocol = baseline.read_json(CONTROL / "protocol.json")
    expected = dict(
        dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
        precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
        effective_csv_sha256=sha256(baseline.csv_data(rows)).hexdigest(),
        torch_version=str(torch.__version__), depth_source="gt", kpt_order="raw",
        model_options=MODEL_OPTIONS, reference_lock_sha256=reference_hash,
    )
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("The saved main-only GT/raw control does not match the comparison")
    lock = baseline.read_json(CONTROL / "selection_lock.json")
    if lock.get("imported_reference_lock_sha256") != reference_hash:
        raise ValueError("The main-only control used a different validation reference")
    return baseline.checked_test_results(CONTROL, CONDITION, lock), lock, reference, reference_hash


def control_with_entrance(rows, lock, csv_path, coco):
    """Measure entrance distance for the saved control, keeping its archived benchmark scores."""
    cache = OUTPUT / "control_entrance.json"
    if cache.is_file():
        diagnostics = baseline.read_json(cache)
    else:
        diagnostics = {}
        for row in rows:
            seed = str(row["seed"])
            weight = CONTROL / lock["selected"][seed]["evaluation_weights"]
            result = baseline.evaluate_ckpt(str(weight), str(csv_path), str(coco), split="test",
                                            model_options=MODEL_OPTIONS, entrance_breakdown=True)
            diagnostics[seed] = {key: value for key, value in result.items() if key.startswith("entrance_")}
        baseline.write_json(cache, diagnostics)
    return [{**row, **diagnostics[str(row["seed"])]} for row in rows]


def write_comparison(control_rows, weighted_rows, reference_hash):
    entrance_keys = tuple(key for key in control_rows[0] if key.startswith("entrance_"))
    metrics = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE", *entrance_keys)
    control_by_seed = {str(row["seed"]): row for row in control_rows}
    records, summary = [], {}
    for profile, rows in (("uniform", control_rows), ("near-2x", weighted_rows)):
        for row in rows:
            seed = str(row["seed"])
            record = {"profile": profile, "condition": CONDITION, "seed": seed,
                      "selected_epoch": int(row["selected_epoch"])}
            for key in metrics:
                value = float(row[key]) if row.get(key) not in ("", None) else None
                prior = control_by_seed[seed].get(key)
                record[key] = value
                record[f"delta_{key}"] = value - float(prior) if value is not None and prior not in ("", None) else None
            records.append(record)
        group = records[-len(rows):]
        summary[profile] = {
            "selected_epochs": {row["seed"]: row["selected_epoch"] for row in group},
            "mean": {key: mean(row[key] for row in group)
                     for key in metrics if all(row[key] is not None for row in group)},
            "paired_delta_mean": {key: mean(row[f"delta_{key}"] for row in group)
                                  for key in metrics if all(row[f"delta_{key}"] is not None for row in group)},
            "paired_delta_sd": {key: stdev(row[f"delta_{key}"] for row in group)
                                for key in metrics if all(row[f"delta_{key}"] is not None for row in group)},
        }
    outfile = OUTPUT / "comparison.csv"
    temporary = outfile.with_suffix(".tmp")
    temporary.write_bytes(baseline.csv_data(records))
    temporary.replace(outfile)
    baseline.write_json(OUTPUT / "comparison.json", {
        "dataset_id": baseline.DATASET_ID, "test_images": baseline.SPLIT_SIZES["test"],
        "condition": CONDITION, "reference_lock_sha256": reference_hash,
        "seeds": list(baseline.SEEDS), "delta": "profile_minus_uniform", "profiles": summary,
    })
    print(f"Comparison saved: {outfile}", flush=True)


def run(rows, coco, dataset, control_rows, control_lock, reference, reference_hash):
    folder = OUTPUT / "near-2x"
    csv_path = baseline.prepare_run(
        folder, rows, dataset,
        extra_sources=("aux_ablation.py", "depth_near_range.py", "entrance_depth.py"),
        depth_source="gt", kpt_order="raw", model_options=MODEL_OPTIONS,
        near_depth_range=list(NEAR_RANGE), reference_lock_sha256=reference_hash,
        control_selection_sha256=baseline.digest(CONTROL / "selection_lock.json"),
        control_test_sha256=baseline.digest(CONTROL / "test_results.csv"),
    )
    if (folder / "test_summary.json").is_file():
        print("Reusing completed near-2x | gt/raw", flush=True)
    else:
        print("Training near-2x | gt/raw | sensor depth [2, 5) m", flush=True)
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                         model_options=MODEL_OPTIONS, near_depth_range=NEAR_RANGE)
                for seed in baseline.SEEDS}
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=reference_hash, model_options=MODEL_OPTIONS,
                          entrance_breakdown=True)
    lock = baseline.read_json(folder / "selection_lock.json")
    weighted = baseline.checked_test_results(folder, CONDITION, lock)
    uniform = control_with_entrance(control_rows, control_lock, csv_path, coco)
    write_comparison(uniform, weighted, reference_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--verify", action="store_true", help="Verify inputs and the saved control without training")
    args = parser.parse_args()
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    control, lock, reference, reference_hash = matched_control(rows, dataset)
    if args.verify:
        print(json.dumps({
            "dataset": dataset, "condition": CONDITION, "near_depth_range": NEAR_RANGE,
            "model_options": MODEL_OPTIONS, "control_epochs": {row["seed"]: row["selected_epoch"] for row in control},
            "new_runs": len(baseline.SEEDS), "reference_lock_sha256": reference_hash, "seeds": baseline.SEEDS,
            "epochs": baseline.EPOCHS, "precision": "FP32", "batch_size": baseline.BASE_CFG["batch_size"],
            "cuda_available": torch.cuda.is_available(),
        }, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        run(rows, coco, dataset, control, lock, reference, reference_hash)


if __name__ == "__main__":
    main()
