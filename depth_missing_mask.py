"""Compare the main-only GT/raw control with validity masking before clipping."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import torch

from aux_ablation import COMPARISON_METRICS, VARIANTS
import final_baseline as baseline

CONDITION = "gt/raw"
ORIGINAL_CONTROL = "auxiliary_task_ablation_v1/main-only/gt_raw"
DEPTH_MASK = "finite_sensor_value_before_clipping"
MODEL_OPTIONS = VARIANTS["main-only"]
PROTOCOL_SETTINGS = dict(depth_source="gt", kpt_order="raw", model_options=MODEL_OPTIONS)


def check_control(local, rows, dataset, *, control_run=ORIGINAL_CONTROL, condition=CONDITION,
                  depth_mask=None, teacher_hash=None, source_reader=None):
    folder = local / control_run
    protocol = baseline.read_json(folder / "protocol.json")
    source, order = condition.split("/")
    expected = dict(dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS, precision="FP32",
                    batch_size=baseline.BASE_CFG["batch_size"], torch_version=str(torch.__version__),
                    effective_csv_sha256=sha256(baseline.csv_data(rows)).hexdigest(),
                    model_options=MODEL_OPTIONS, depth_source=source, kpt_order=order)
    if teacher_hash is not None:
        expected["teacher_coverage_sha256"] = teacher_hash
    if depth_mask is not None:
        expected["depth_mask"] = depth_mask
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("Saved main-only control uses a different dataset or training protocol")
    if baseline.digest(folder / "final_dataset.csv") != expected["effective_csv_sha256"]:
        raise ValueError("The main-only control manifest was modified")

    for name, expected_hash in protocol["source_sha256"].items():
        if name == "dataset.py" and depth_mask is None:
            continue
        # The training sources match with either of Git's Windows newline conventions.
        data = source_reader(name) if source_reader else (baseline.ROOT / name).read_bytes()
        source = data.replace(b"\r\n", b"\n")
        if expected_hash not in {sha256(source).hexdigest(), sha256(source.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"Training source differs from the saved control: {name}")

    selection = folder / "selection_lock.json"
    lock = baseline.read_json(selection)
    reference = local / baseline.RESULTS.name / "selection_lock.json"
    reference_hash = baseline.digest(reference)
    if (reference_hash != lock["imported_reference_lock_sha256"]
            or reference_hash != protocol["reference_lock_sha256"]
            or lock["reference_validation_mean"] != baseline.read_json(reference)["reference_validation_mean"]):
        raise ValueError("The main-only control has a different validation reference")
    metrics = baseline.checked_test_results(folder, condition, lock)
    return metrics, lock["reference_validation_mean"], reference_hash, baseline.digest(selection)


def write_comparison(output, control, corrected, reference_hash, control_hash, *,
                     control_run=ORIGINAL_CONTROL, treatment="corrected", condition=CONDITION):
    metrics = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE")
    rows = []
    summary = {}
    for original, changed in zip(control, corrected, strict=True):
        if original["seed"] != changed["seed"]:
            raise ValueError("Control and corrected results use different seeds")
        row = dict(seed=int(changed["seed"]), control_epoch=int(original["selected_epoch"]),
                   **{f"{treatment}_epoch": int(changed["selected_epoch"])})
        for metric in metrics:
            control_value, corrected_value = float(original[metric]), float(changed[metric])
            row.update({f"control_{metric}": control_value, f"{treatment}_{metric}": corrected_value,
                        f"delta_{metric}": corrected_value - control_value})
        rows.append(row)
    for metric in metrics:
        deltas = [row[f"delta_{metric}"] for row in rows]
        summary[metric] = dict(control=mean(row[f"control_{metric}"] for row in rows),
                               paired_delta_mean=mean(deltas), paired_delta_sd=stdev(deltas),
                               **{treatment: mean(row[f"{treatment}_{metric}"] for row in rows)})
    temporary = output / "comparison.csv.tmp"
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output / "comparison.csv")
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, delta=f"{treatment}_minus_control",
        control=control_run.removesuffix("/" + condition.replace("/", "_")),
        dataset_id=baseline.DATASET_ID, test_images=baseline.SPLIT_SIZES["test"],
        reference_lock_sha256=reference_hash, control_selection_sha256=control_hash, metrics=summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", choices=(CONDITION,), default=CONDITION)
    parser.add_argument("--verify", action="store_true", help="Check the matched control without training")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    local = workspace / ".local"
    data = args.data_root or workspace / "data"
    if args.data_root is None and not data.is_dir():
        data = workspace.parent / "SparseCompletion_data"
    rows, coco, dataset = baseline.final_inputs(data.resolve())
    control, reference, reference_hash, control_hash = check_control(local, rows, dataset)
    output = local / "depth_missing_mask_v1" / "gt_raw"
    if args.verify:
        print(json.dumps(dict(condition=CONDITION, dataset_id=baseline.DATASET_ID, control="main-only",
                              model_options=MODEL_OPTIONS, seeds=baseline.SEEDS, epochs=baseline.EPOCHS,
                              batch_size=baseline.BASE_CFG["batch_size"], cuda_available=torch.cuda.is_available(),
                              completed=(output / "test_summary.json").is_file(), output=str(output)), indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=("aux_ablation.py", "depth_missing_mask.py"),
            **PROTOCOL_SETTINGS, reference_lock_sha256=reference_hash, control_selection_sha256=control_hash,
            depth_mask=DEPTH_MASK,
        )
        selection = output / "selection_lock.json"
        if not (output / "test_summary.json").is_file():
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=output, **PROTOCOL_SETTINGS)
                    for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=output, reference=reference,
                              reference_hash=reference_hash, model_options=MODEL_OPTIONS)
        corrected = baseline.checked_test_results(output, CONDITION, baseline.read_json(selection))
        write_comparison(output, control, corrected, reference_hash, control_hash)
        print(f"Paired results: {output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
