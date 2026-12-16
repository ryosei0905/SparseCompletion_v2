"""Compare encoder PCGrad against the saved main-only runs on the fixed final split."""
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
from pcgrad import TASKS, backward


CONTROL = "auxiliary_task_ablation_v1/main-only"
CONTROL_REVISION = "57c016717df9aafce6180e0125f1aec019af6d0b"
EXPERIMENT = "pcgrad_main_only_v1"
ZONED = "depth_zoned_rmse_main_only_v1"
OPTIONS = VARIANTS["main-only"]
TRAINING_SETTINGS = {"gradient_update": "encoder_pcgrad", "task_groups": list(TASKS),
                     "sensor_mask": "original_main_only"}


def source_matches(content, expected):
    lf = content.replace(b"\r\n", b"\n")
    return expected in {sha256(lf).hexdigest(), sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def check_control(folder, local, rows, dataset, condition, teacher_hash):
    source, order = condition.split("/")
    settings = dict(model_options=OPTIONS, depth_source=source, kpt_order=order)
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
    changed = {"aux_ablation.py", "train_v3.py", "final_baseline.py"}
    for name, expected_hash in protocol["source_sha256"].items():
        content = (subprocess.check_output(["git", "show", f"{CONTROL_REVISION}:{name}"], cwd=baseline.ROOT)
                   if name in changed else (baseline.ROOT / name).read_bytes())
        if not source_matches(content, expected_hash):
            raise ValueError(f"The main-only source differs for {condition}: {name}")
    selection = folder / "selection_lock.json"
    lock = baseline.read_json(selection)
    if (lock["imported_reference_lock_sha256"] != reference_hash
            or lock["reference_validation_mean"] != reference):
        raise ValueError(f"The validation reference differs for {condition}")
    results = baseline.checked_test_results(folder, condition, lock)
    return results, settings, reference, reference_hash, baseline.digest(selection)


def check_zoned(control, zoned, reference_hash, control_hash):
    from gradient_diagnostics import ZONED_WEIGHT
    from zoned_depth_loss import DEPTH_BANDS, RMSE_EPSILON_M

    control_protocol = baseline.read_json(control / "protocol.json")
    protocol = baseline.read_json(zoned / "protocol.json")
    expected = {key: value for key, value in control_protocol.items() if key != "source_sha256"}
    expected.update(depth_bands_m=[list(band) for band in DEPTH_BANDS],
                    depth_zones_weight=ZONED_WEIGHT, rmse_epsilon_m=RMSE_EPSILON_M,
                    control_selection_sha256=control_hash)
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(zoned / "final_dataset.csv") != baseline.digest(control / "final_dataset.csv")
            or baseline.read_json(zoned / "selection_lock.json")["imported_reference_lock_sha256"] != reference_hash
            or not source_matches((baseline.ROOT / "zoned_depth_loss.py").read_bytes(),
                                  protocol["source_sha256"]["zoned_depth_loss.py"])):
        raise ValueError("The saved zoned-RMSE run differs from the paired diagnostic protocol")


def write_comparison(output, control, candidate, condition, reference_hash, control_hash):
    metrics = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE")
    rows = []
    for original, changed in zip(control, candidate, strict=True):
        if original["seed"] != changed["seed"]:
            raise ValueError("Control and PCGrad results use different seeds")
        row = dict(seed=int(changed["seed"]), control_epoch=int(original["selected_epoch"]),
                   pcgrad_epoch=int(changed["selected_epoch"]))
        for metric in metrics:
            before, after = float(original[metric]), float(changed[metric])
            row.update({f"control_{metric}": before, f"pcgrad_{metric}": after, f"delta_{metric}": after - before})
        rows.append(row)
    summary = {}
    for metric in metrics:
        deltas = [row[f"delta_{metric}"] for row in rows]
        summary[metric] = dict(control=mean(row[f"control_{metric}"] for row in rows),
                               pcgrad=mean(row[f"pcgrad_{metric}"] for row in rows),
                               paired_delta_mean=mean(deltas), paired_delta_sd=stdev(deltas))
    temporary = output / "comparison.csv.tmp"
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output / "comparison.csv")
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, control=CONTROL, control_revision=CONTROL_REVISION,
        delta="pcgrad_minus_control", dataset_id=baseline.DATASET_ID, test_images=baseline.SPLIT_SIZES["test"],
        reference_lock_sha256=reference_hash, control_selection_sha256=control_hash, metrics=summary,
    ))


def run_condition(local, rows, coco, dataset, condition, teacher_hash, args):
    slug = condition.replace("/", "_")
    control_folder = local / CONTROL / slug
    control, settings, reference, reference_hash, control_hash = check_control(
        control_folder, local, rows, dataset, condition, teacher_hash,
    )
    output = local / EXPERIMENT / slug
    completed = (output / "test_summary.json").is_file()
    print(json.dumps(dict(
        condition=condition, control=f"{CONTROL}/{slug}", reuse_control=True, **TRAINING_SETTINGS,
        model_options=OPTIONS, seeds=baseline.SEEDS, epochs=baseline.EPOCHS, precision="FP32",
        batch_size=baseline.BASE_CFG["batch_size"], candidate_completed=completed,
        cuda_available=torch.cuda.is_available(), output=str(output)), ensure_ascii=False), flush=True)
    if args.verify:
        return
    if args.diagnose:
        from gradient_diagnostics import diagnose

        zoned = None
        if args.paired_zoned:
            zoned = local / ZONED / slug
            if not (zoned / "selection_lock.json").is_file():
                raise FileNotFoundError(f"No saved zoned-RMSE comparison for {condition}; use --diagnose alone")
            check_zoned(control_folder, zoned, reference_hash, control_hash)
        diagnose(control_folder, output, coco, condition, zoned=zoned, requested_epochs=args.epoch,
                 batches=args.batches)
        return
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=("aux_ablation.py", "pcgrad.py", "pcgrad_experiment.py"),
            **settings, **TRAINING_SETTINGS, import_commit=IMPORT_REVISION, control_revision=CONTROL_REVISION,
            reference_lock_sha256=reference_hash, control_selection_sha256=control_hash,
            teacher_coverage_sha256=teacher_hash,
        )
        if not (output / "test_summary.json").is_file():
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=output, **settings,
                                             backward_hook=backward) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=output, reference=reference,
                              reference_hash=reference_hash, model_options=OPTIONS)
        lock = baseline.read_json(output / "selection_lock.json")
        if (lock["imported_reference_lock_sha256"] != reference_hash
                or lock["reference_validation_mean"] != reference):
            raise ValueError(f"PCGrad used a different validation reference: {condition}")
        candidate = baseline.checked_test_results(output, condition, lock)
        write_comparison(output, control, candidate, condition, reference_hash, control_hash)
        print(f"Paired results: {output / 'comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Training supervision (default: gt/raw)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--verify", action="store_true", help="Check data and paired controls without training")
    modes.add_argument("--diagnose", action="store_true", help="Measure gradients of saved weights without updating")
    parser.add_argument("--paired-zoned", action="store_true", help="Also diagnose matching saved zoned-RMSE weights")
    parser.add_argument("--epoch", type=int, nargs="+", help="Use these common saved epochs (default: all available)")
    parser.add_argument("--batches", type=int, help="Diagnostic train batches per checkpoint (default: 20)")
    args = parser.parse_args()
    if not args.diagnose and (args.paired_zoned or args.epoch or args.batches is not None):
        parser.error("--paired-zoned, --epoch and --batches require --diagnose")
    if args.epoch and any(e <= baseline.BASE_CFG["detection_start_epoch"] or e > baseline.EPOCHS for e in args.epoch):
        parser.error("--epoch must select trained epochs 6 through 100")
    if args.batches is not None and not 1 <= args.batches <= baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]:
        parser.error("--batches must be between 1 and the number of full training batches")
    if args.batches is None:
        args.batches = 20
    requested = args.condition or ["gt/raw"]
    conditions = [cond for cond in baseline.CONDITIONS if "all" in requested or cond in requested]
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training and checkpoint diagnostics")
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
        run_condition(local, train_rows, coco, dataset, condition, teacher_hash, args)


if __name__ == "__main__":
    main()
