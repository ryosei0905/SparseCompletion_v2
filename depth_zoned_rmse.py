"""Add V19's zoned RMSE term to the original auxiliary-ablation main-only model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess

from filelock import FileLock
import torch

from aux_ablation import COMPARISON_METRICS, IMPORT_REVISION, VARIANTS, teacher_manifest
import final_baseline as baseline
from zoned_depth_loss import DEPTH_BANDS, RMSE_EPSILON_M


CONTROL_RUN = "auxiliary_task_ablation_v1/main-only"
CONTROL_REVISION = "57c016717df9aafce6180e0125f1aec019af6d0b"
EXPERIMENT = "depth_zoned_rmse_main_only_v1"
MODEL_OPTIONS = VARIANTS["main-only"]
DEPTH_ZONES_WEIGHT = 0.25
BANDS_M = [list(bounds) for bounds in DEPTH_BANDS]
SOURCES = ("aux_ablation.py", "depth_zoned_rmse.py", "zoned_depth_loss.py")


def control_source(name):
    if name in {"aux_ablation.py", "train_v3.py", "final_baseline.py"}:
        # Compare the saved sources to their versions before the loss was added.
        return subprocess.check_output(["git", "show", f"{CONTROL_REVISION}:{name}"], cwd=baseline.ROOT)
    return (baseline.ROOT / name).read_bytes()


def check_control(local, rows, dataset, condition, teacher_hash):
    slug = condition.replace("/", "_")
    folder = local / CONTROL_RUN / slug
    source, order = condition.split("/")
    settings = dict(model_options=MODEL_OPTIONS, depth_source=source, kpt_order=order)
    reference_file = local / baseline.RESULTS.name / "selection_lock.json"
    reference = baseline.read_json(reference_file)["reference_validation_mean"]
    reference_hash = baseline.digest(reference_file)
    manifest_hash = sha256(baseline.csv_data(rows)).hexdigest()
    expected = dict(**settings, dataset=dataset, effective_csv_sha256=manifest_hash,
                    torch_version=str(torch.__version__), seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                    batch_size=baseline.BASE_CFG["batch_size"], precision="FP32", import_commit=IMPORT_REVISION,
                    reference_lock_sha256=reference_hash, teacher_coverage_sha256=teacher_hash)
    protocol = baseline.read_json(folder / "protocol.json")
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(folder / "final_dataset.csv") != manifest_hash):
        raise ValueError(f"The saved main-only protocol differs for {condition}")
    for name, expected_hash in protocol["source_sha256"].items():
        content = control_source(name).replace(b"\r\n", b"\n")
        if expected_hash not in {sha256(content).hexdigest(),
                                 sha256(content.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"The main-only source differs for {condition}: {name}")
    selection = folder / "selection_lock.json"
    lock = baseline.read_json(selection)
    if (lock["imported_reference_lock_sha256"] != reference_hash
            or lock["reference_validation_mean"] != reference):
        raise ValueError(f"The validation reference differs for {condition}")
    control = baseline.checked_test_results(folder, condition, lock)
    return control, settings, reference, reference_hash, baseline.digest(selection)


def write_comparison(output, control, candidate, condition, reference_hash, control_hash):
    metrics = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE")
    rows = []
    for original, changed in zip(control, candidate, strict=True):
        if original["seed"] != changed["seed"]:
            raise ValueError("Control and treatment results use different seeds")
        row = dict(seed=int(changed["seed"]), control_epoch=int(original["selected_epoch"]),
                   zoned_rmse_epoch=int(changed["selected_epoch"]))
        for metric in metrics:
            before, after = float(original[metric]), float(changed[metric])
            row.update({f"control_{metric}": before, f"zoned_rmse_{metric}": after, f"delta_{metric}": after - before})
        rows.append(row)

    summary = {}
    for metric in metrics:
        delta = [row[f"delta_{metric}"] for row in rows]
        summary[metric] = dict(control=mean(row[f"control_{metric}"] for row in rows),
                               zoned_rmse=mean(row[f"zoned_rmse_{metric}"] for row in rows),
                               paired_delta_mean=mean(delta), paired_delta_sd=stdev(delta))
    temporary = output / "comparison.csv.tmp"
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output / "comparison.csv")
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, control=CONTROL_RUN, depth_bands_m=BANDS_M, depth_zones_weight=DEPTH_ZONES_WEIGHT,
        delta="zoned_rmse_minus_control", dataset_id=baseline.DATASET_ID, test_images=baseline.SPLIT_SIZES["test"],
        reference_lock_sha256=reference_hash, control_selection_sha256=control_hash, metrics=summary,
    ))


def run_condition(local, rows, coco, dataset, condition, teacher_hash, *, verify):
    control, settings, reference, reference_hash, control_hash = check_control(
        local, rows, dataset, condition, teacher_hash,
    )
    slug = condition.replace("/", "_")
    output = local / EXPERIMENT / slug
    completed = (output / "test_summary.json").is_file()
    print(json.dumps(dict(
        condition=condition, dataset_id=baseline.DATASET_ID, control=f"{CONTROL_RUN}/{slug}", reuse_control=True,
        depth_bands_m=BANDS_M, depth_zones_weight=DEPTH_ZONES_WEIGHT, model_options=MODEL_OPTIONS,
        sensor_mask="original_main_only", seeds=baseline.SEEDS, epochs=baseline.EPOCHS, precision="FP32",
        batch_size=baseline.BASE_CFG["batch_size"], candidate_completed=completed,
        new_seed_runs_upper_bound=0 if completed else len(baseline.SEEDS),
        cuda_available=torch.cuda.is_available(), output=str(output)), ensure_ascii=False), flush=True)
    if verify:
        return
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=SOURCES, **settings, import_commit=IMPORT_REVISION,
            reference_lock_sha256=reference_hash, control_selection_sha256=control_hash,
            teacher_coverage_sha256=teacher_hash, depth_bands_m=BANDS_M, depth_zones_weight=DEPTH_ZONES_WEIGHT,
            rmse_epsilon_m=RMSE_EPSILON_M,
        )
        if not (output / "test_summary.json").is_file():
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=output, **settings,
                                             depth_zones_weight=DEPTH_ZONES_WEIGHT) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=output, reference=reference,
                              reference_hash=reference_hash, model_options=MODEL_OPTIONS)
        lock = baseline.read_json(output / "selection_lock.json")
        if lock["imported_reference_lock_sha256"] != reference_hash:
            raise ValueError(f"The treatment selected a different validation reference: {condition}")
        candidate = baseline.checked_test_results(output, condition, lock)
        write_comparison(output, control, candidate, condition, reference_hash, control_hash)
        print(f"Paired results: {output / 'comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Training supervision (default: gt/raw)")
    parser.add_argument("--verify", action="store_true", help="Check data and paired controls without training")
    args = parser.parse_args()
    requested = args.condition or ["gt/raw"]
    conditions = [cond for cond in baseline.CONDITIONS if "all" in requested or cond in requested]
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
    teachers = (teacher_manifest(rows, grid=local / baseline.GRID.name)
                if any(cond.startswith("pseudo/") for cond in conditions) else None)
    for condition in conditions:
        train_rows, teacher_hash = teachers if condition.startswith("pseudo/") else (rows, None)
        run_condition(local, train_rows, coco, dataset, condition, teacher_hash, verify=args.verify)


if __name__ == "__main__":
    main()
