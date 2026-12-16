"""Compare one entrance distance per crossing against the saved dense main-only model."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import subprocess

from filelock import FileLock
import torch

from aux_ablation import COMPARISON_METRICS, IMPORT_REVISION, VARIANTS, teacher_manifest
from entrance_distance import METRICS, MIN_PIXELS, RADIUS, NEAR_M
from evaluate_v3 import evaluate_ckpt
import final_baseline as baseline


CONTROL = "auxiliary_task_ablation_v1/main-only"
CONTROL_REVISION = "57c016717df9aafce6180e0125f1aec019af6d0b"
EXPERIMENT = "entrance_distance_regression_v1"
OPTIONS = VARIANTS["main-only"]
CANDIDATE_OPTIONS = {**OPTIONS, "entrance_regression": True}
SELECTION = "same_saved_control_epochs_per_seed"
CHANGED_BASE_SOURCES = {"aux_ablation.py", "train_v3.py", "final_baseline.py", "evaluate_v3.py", "model.py"}
REPORT_KEYS = (
    *[key for key in COMPARISON_METRICS if key not in {"RMSE", "0-5m_RMSE", "2-5m_RMSE"}],
    *[f"entrance_{band}_{metric}" for band in ("all", "2-5m")
      for metric in ("eligible", "count", "MAE_m", "RMSE_m", "P90_m")],
    "parameters",
)


def source_matches(content, expected):
    lf = content.replace(b"\r\n", b"\n")
    return expected in {sha256(lf).hexdigest(), sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


def verify_control(local, rows, dataset, condition, teacher_hash):
    source, order = condition.split("/")
    folder = local / CONTROL / condition.replace("/", "_")
    selection = folder / "selection_lock.json"
    lock = baseline.read_json(selection)
    reference_lock = local / baseline.RESULTS.name / "selection_lock.json"
    manifest_hash = sha256(baseline.csv_data(rows)).hexdigest()
    expected = dict(dataset=dataset, effective_csv_sha256=manifest_hash, model_options=OPTIONS,
                    depth_source=source, kpt_order=order, teacher_coverage_sha256=teacher_hash,
                    torch_version=str(torch.__version__), seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                    batch_size=baseline.BASE_CFG["batch_size"], precision="FP32", import_commit=IMPORT_REVISION,
                    reference_lock_sha256=baseline.digest(reference_lock))
    protocol = baseline.read_json(folder / "protocol.json")
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(folder / "final_dataset.csv") != manifest_hash
            or lock["imported_reference_lock_sha256"] != expected["reference_lock_sha256"]):
        raise ValueError(f"The saved main-only protocol differs for {condition}")
    for name, expected_hash in protocol["source_sha256"].items():
        content = (subprocess.check_output(["git", "show", f"{CONTROL_REVISION}:{name}"], cwd=baseline.ROOT)
                   if name in CHANGED_BASE_SOURCES else (baseline.ROOT / name).read_bytes())
        if not source_matches(content, expected_hash):
            raise ValueError(f"The inherited main-only source differs for {condition}: {name}")
    baseline.checked_test_results(folder, condition, lock)
    paths = {}
    hashes = {}
    for seed in baseline.SEEDS:
        entry = lock["selected"][str(seed)]
        final = folder / f"seed_{seed}" / "epochs" / f"epoch_{baseline.EPOCHS:03d}.pt"
        paths[seed] = {int(entry["epoch"]): folder / entry["evaluation_weights"], baseline.EPOCHS: final}
        hashes[str(seed)] = {str(epoch): baseline.digest(path) for epoch, path in paths[seed].items()}
        if hashes[str(seed)][str(entry["epoch"])] != entry["sha256"]:
            raise ValueError(f"Saved checkpoint differs for {condition}, seed {seed}")
    return folder, paths, hashes, baseline.digest(selection)


def checkpoint_eval(checkpoint, name, csv_path, coco, options, split):
    row = evaluate_ckpt(str(checkpoint), str(csv_path), str(coco), checkpoint_name=name,
                        model_options=options, split=split, include_entrance=True, final_breakdown=True)
    if row["n_samples"] != baseline.SPLIT_SIZES[split]:
        raise ValueError(f"Unexpected {split} evaluation size")
    if any(row.get(key) is None or not isfinite(row[key]) for key in METRICS):
        raise ValueError(f"Nonfinite common metrics in the {split} evaluation: {checkpoint}")
    return row


def control_validation(output, paths, hashes, csv_path, coco, name):
    cache = output / "control_validation.json"
    if cache.is_file():
        saved = baseline.read_json(cache)
        if saved["checkpoint_sha256"] != hashes:
            raise ValueError("Saved control validation is for different weights")
        return saved["validation"]
    validation = {}
    for seed, saved in paths.items():
        validation[str(seed)] = {
            str(epoch): checkpoint_eval(weights, name, csv_path, coco, OPTIONS, "val")
            for epoch, weights in sorted(saved.items())
        }
        print(f"Measured main-only validation: seed {seed}, epochs {sorted(saved)}", flush=True)
    baseline.write_json(cache, {"checkpoint_sha256": hashes, "validation": validation})
    return validation


def shared_selection(control, candidate, reference, paths):
    selected = {}
    for seed in baseline.SEEDS:
        epochs = set(paths[seed])
        first = [{"epoch": int(epoch), **validation} for epoch, validation in control[str(seed)].items()]
        second = [{"epoch": row["epoch"], **row["validation"]} for row in candidate[seed][0]
                  if row["epoch"] in epochs]
        if {row["epoch"] for row in first} != epochs or {row["epoch"] for row in second} != epochs:
            raise ValueError(f"The validation epoch pool differs for seed {seed}")
        selected[seed] = (baseline.select(first, reference, METRICS), baseline.select(second, reference, METRICS))
    return selected


def paired_summary(rows):
    summary = {}
    for key in REPORT_KEYS:
        pairs = [(row[f"control_{key}"], row[f"regression_{key}"]) for row in rows
                 if row[f"delta_{key}"] is not None]
        if pairs:
            deltas = [after - before for before, after in pairs]
            summary[key] = dict(control=mean(before for before, _ in pairs),
                                regression=mean(after for _, after in pairs), paired_seeds=len(pairs),
                                paired_delta_mean=mean(deltas), paired_delta_sd=stdev(deltas) if len(pairs) > 1 else None)
    return summary


def finalize(output, control, paths, runs, csv_path, coco, condition, control_hash):
    source, order = condition.split("/")
    dense_name = baseline.run_name(dict(baseline.BASE_CFG, depth_source=source, kpt_order=order))
    reference = {key: mean(control[str(seed)][str(baseline.EPOCHS)][key] for seed in baseline.SEEDS)
                 for key in METRICS}
    if not all(isfinite(v) and v > 0 for v in reference.values()):
        raise ValueError("The epoch-100 control validation reference must be finite and positive")
    selected = shared_selection(control, runs, reference, paths)
    lock = {"selection": SELECTION, "condition": condition, "reference_epoch": baseline.EPOCHS,
            "reference_validation_mean": reference, "metrics": list(METRICS),
            "control_selection_sha256": control_hash, "selected": {}, "control_selected": {},
            "eligible_epochs_by_seed": {}}
    checkpoints = {}
    for seed, (before, after) in selected.items():
        _, weights, name = runs[seed]
        dense_checkpoint = paths[seed][before["epoch"]]
        epoch_checkpoint = weights / f"epoch_{after['epoch']:03d}.pt"
        selected_path = weights.parent / f"{name}_last.pt"
        checkpoints[seed] = (dense_checkpoint, epoch_checkpoint, selected_path, name)
        lock["eligible_epochs_by_seed"][str(seed)] = sorted(paths[seed])
        for key, row, path in (("control_selected", before, dense_checkpoint), ("selected", after, epoch_checkpoint)):
            lock[key][str(seed)] = {
                "epoch": row["epoch"], "validation": {metric: row[metric] for metric in METRICS},
                "relative_improvement_mean": baseline.score(row, reference, METRICS), "sha256": baseline.digest(path),
            }
        lock["selected"][str(seed)].update(epoch_weights=str(epoch_checkpoint.relative_to(output)),
                                          evaluation_weights=str(selected_path.relative_to(output)))
    lock_path = output / "selection_lock.json"
    if lock_path.is_file() and baseline.read_json(lock_path) != lock:
        raise ValueError("Validation selection differs from the saved lock")
    baseline.write_json(lock_path, lock)
    rows = []
    candidate_tests = []
    for seed, (dense_checkpoint, epoch_checkpoint, selected_path, name) in checkpoints.items():
        entry = lock["selected"][str(seed)]
        if not selected_path.is_file() or baseline.digest(selected_path) != entry["sha256"]:
            temp = selected_path.with_suffix(".tmp")
            temp.write_bytes(epoch_checkpoint.read_bytes())
            temp.replace(selected_path)
        scores = (
            checkpoint_eval(dense_checkpoint, dense_name, csv_path, coco, OPTIONS, "test"),
            checkpoint_eval(selected_path, name, csv_path, coco, CANDIDATE_OPTIONS, "test"),
        )
        candidate_tests.append(dict(seed=seed, selected_epoch=entry["epoch"], **scores[1]))
        row = dict(seed=seed, control_epoch=lock["control_selected"][str(seed)]["epoch"], regression_epoch=entry["epoch"])
        for key in REPORT_KEYS:
            before, after = (float(result[key]) if result[key] is not None and isfinite(result[key]) else None
                             for result in scores)
            if key in {"entrance_2-5m_eligible", "entrance_all_eligible"} and before != after:
                raise ValueError(f"Entrance evaluation targets differ for seed {seed}: {key}")
            delta = after - before if before is not None and after is not None else None
            row.update({f"control_{key}": before, f"regression_{key}": after, f"delta_{key}": delta})
        if condition.endswith("/canonical"):
            for key in ("canonical_entrance_pair_matches", "canonical_entrance_pair_count"):
                if scores[0][key] != scores[1][key]:
                    raise ValueError(f"Canonical point evaluation differs for seed {seed}: {key}")
                row[key] = scores[0][key]
        rows.append(row)
        print(f"Compared selected test checkpoints for seed {seed}", flush=True)
    summary = paired_summary(rows)
    temporary = output / "comparison.csv.tmp"
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output / "comparison.csv")
    temporary = output / "test_results.csv.tmp"
    temporary.write_bytes(baseline.csv_data(candidate_tests))
    temporary.replace(output / "test_results.csv")
    baseline.write_json(output / "test_summary.json", dict(
        dataset_id=baseline.DATASET_ID, seeds=list(baseline.SEEDS), test_images=baseline.SPLIT_SIZES["test"],
        selected_epochs={seed: entry["epoch"] for seed, entry in lock["selected"].items()},
        test_mean={key: row["regression"] for key, row in summary.items()},
    ))
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, test_images=baseline.SPLIT_SIZES["test"], selection=lock,
        delta="regression_minus_control", metrics=summary,
    ))
    print(f"Paired test results: {output / 'comparison.csv'}", flush=True)


def run(local, rows, coco, dataset, condition, teacher_hash, args):
    folder, paths, hashes, control_hash = verify_control(local, rows, dataset, condition, teacher_hash)
    output = local / EXPERIMENT / folder.name
    pools = {seed: sorted(files) for seed, files in paths.items()}
    print(f"{condition}: verified main-only; shared selection epochs {pools}; output {output}", flush=True)
    if args.verify:
        return
    source, order = condition.split("/")
    output.mkdir(parents=True, exist_ok=True)
    settings = dict(depth_source=source, kpt_order=order, model_options=CANDIDATE_OPTIONS)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=("entrance_distance.py", "entrance_regression.py", "aux_ablation.py"),
            **settings, control_revision=CONTROL_REVISION, selection=SELECTION,
            control_selection_sha256=control_hash, control_checkpoint_sha256=hashes,
            teacher_coverage_sha256=teacher_hash, entrance_radius=RADIUS, entrance_minimum_pixels=MIN_PIXELS,
            evaluation_near_m=list(NEAR_M),
        )
        if (output / "comparison.json").is_file() and (output / "comparison.csv").is_file():
            lock = baseline.read_json(output / "selection_lock.json")
            baseline.checked_test_results(output, condition, lock)
            print(f"Completed comparison: {output / 'comparison.csv'}", flush=True)
            return
        name = baseline.run_name(dict(baseline.BASE_CFG, depth_source=source, kpt_order=order))
        val = control_validation(output, paths, hashes, csv_path, coco, name)
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=output,
                                         **settings, metric_keys=METRICS) for seed in baseline.SEEDS}
        finalize(output, val, paths, runs, csv_path, coco, condition, control_hash)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Default: gt/raw")
    parser.add_argument("--verify", action="store_true", help="Verify matched saved controls and data without training")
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
        run(local, train_rows, coco, dataset, condition, teacher_hash, args)


if __name__ == "__main__":
    main()
