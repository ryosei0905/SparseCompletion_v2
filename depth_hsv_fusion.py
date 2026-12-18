"""Compare RGB, depth-side S/V, and depth-side circular H/S/V fusion."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
import subprocess

from filelock import FileLock
import torch

import final_baseline as baseline
from aux_ablation import COMPARISON_METRICS, IMPORT_REVISION, VARIANTS, teacher_manifest
from entrance_evaluation import ENTRANCE_METRICS


CONTROL_REVISION = "57c016717df9aafce6180e0125f1aec019af6d0b"
CONTROL_RUN = "auxiliary_task_ablation_v1/main-only"
SV_REVISION = "96b9a28ebef9b3b31063e44e392b5aa61d1ae5d3"
SV_RUN = "depth_hsv_fusion_v1"
EXPERIMENT = "depth_hsv_fusion_v2"
CONTROL_OPTIONS = VARIANTS["main-only"]
SV_OPTIONS = {**CONTROL_OPTIONS, "depth_sv_fusion": True}
MODEL_OPTIONS = {**CONTROL_OPTIONS, "depth_hue_fusion": True}
SOURCES = ("aux_ablation.py", "entrance_evaluation.py", "depth_hsv_fusion.py")
METRICS = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE", *ENTRANCE_METRICS)
ENTRANCE_COUNTS = ("entrance_2-5m_count", "entrance_2-5m_gt_position_count",
                   "entrance_2-5m_predicted_position_count")


def check_control(folder, csv_hash, dataset, settings, reference, revision):
    expected = dict(**settings, dataset=dataset, effective_csv_sha256=csv_hash,
                    torch_version=str(torch.__version__), seeds=list(baseline.SEEDS),
                    epochs=baseline.EPOCHS, batch_size=baseline.BASE_CFG["batch_size"], precision="FP32")
    protocol = baseline.read_json(folder / "protocol.json")
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(folder / "final_dataset.csv") != csv_hash):
        raise ValueError(f"The saved control protocol differs: {folder}")
    for name, stored in protocol["source_sha256"].items():
        content = subprocess.check_output(
            ["git", "show", f"{revision}:{name}"], cwd=baseline.ROOT,
        ).replace(b"\r\n", b"\n")
        if stored not in {sha256(content).hexdigest(), sha256(content.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"The saved control source differs: {folder}: {name}")
    lock_path = folder / "selection_lock.json"
    lock = baseline.read_json(lock_path)
    if (lock["imported_reference_lock_sha256"] != settings["reference_lock_sha256"]
            or lock["reference_validation_mean"] != reference):
        raise ValueError(f"The saved control validation reference differs: {folder}")
    condition = f'{settings["depth_source"]}/{settings["kpt_order"]}'
    baseline.checked_test_results(folder, condition, lock)
    return lock, baseline.digest(lock_path)


def write_comparison(output, condition, evaluations, reference_hash, control_hashes):
    controls = tuple(control_hashes)
    rows = []
    names = tuple(evaluations)
    for group in zip(*evaluations.values(), strict=True):
        if (len({int(record["seed"]) for record in group}) != 1
                or len({int(record[ENTRANCE_COUNTS[0]]) for record in group}) != 1):
            raise ValueError("Models used different seeds or entrance targets")
        row = {"seed": int(group[0]["seed"])}
        for name, record in zip(names, group, strict=True):
            row[f"{name}_epoch"] = int(record["selected_epoch"])
            for key in ENTRANCE_COUNTS:
                row[f"{name}_{key}"] = int(record[key])
            for key in METRICS:
                value = float(record[key]) if record[key] not in ("", None) else None
                row[f"{name}_{key}"] = value if value is not None and isfinite(value) else None
        for key in METRICS:
            candidate = row[f"rgb_svh_{key}"]
            for name in controls:
                control = row[f"{name}_{key}"]
                row[f"delta_vs_{name}_{key}"] = candidate - control if None not in (candidate, control) else None
        rows.append(row)

    summary = {}
    for key in METRICS:
        means = {}
        for name in names:
            values = [row[f"{name}_{key}"] for row in rows]
            means[name] = mean(values) if None not in values else None
        deltas = {}
        for name in controls:
            values = [row[f"delta_vs_{name}_{key}"] for row in rows]
            deltas[name] = {"mean": mean(values), "sd": stdev(values)} if None not in values else None
        summary[key] = {"mean": means, "paired_delta_vs": deltas}
    table = output / "comparison.csv.tmp"
    table.write_bytes(baseline.csv_data(rows))
    table.replace(output / "comparison.csv")
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, models=list(names), control_revisions={"rgb": CONTROL_REVISION, "rgb_sv": SV_REVISION},
        model_options=MODEL_OPTIONS, delta="rgb_svh_minus_control", reference_lock_sha256=reference_hash,
        control_selection_sha256=control_hashes, dataset_id=baseline.DATASET_ID,
        test_images=baseline.SPLIT_SIZES["test"], seeds=baseline.SEEDS, metrics=summary,
    ))


def run_condition(output, controls, rows, coco, dataset, settings, reference):
    condition = f'{settings["depth_source"]}/{settings["kpt_order"]}'
    control_hashes = {name: spec[2] for name, spec in controls.items()}
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=SOURCES, **{**settings, "model_options": MODEL_OPTIONS},
            control_revision=CONTROL_REVISION, control_selection_sha256=control_hashes["rgb"],
        )
        reference_hash = settings["reference_lock_sha256"]
        if not (output / "test_summary.json").is_file():
            runs = {
                seed: baseline.train_seed(
                    seed, csv_path, coco, output_root=output, depth_source=settings["depth_source"],
                    kpt_order=settings["kpt_order"], model_options=MODEL_OPTIONS,
                )
                for seed in baseline.SEEDS
            }
            baseline.finalize(runs, csv_path, coco, output_root=output, reference=reference,
                              reference_hash=reference_hash, model_options=MODEL_OPTIONS, entrance_breakdown=True)
        lock = baseline.read_json(output / "selection_lock.json")
        if (lock["imported_reference_lock_sha256"] != reference_hash
                or lock["reference_validation_mean"] != reference):
            raise ValueError(f"RGB+SVH weights use a different validation reference: {condition}")
        candidate = baseline.checked_test_results(output, condition, lock)
        report = output / "comparison.json"
        if report.is_file() and (output / "comparison.csv").is_file():
            if baseline.read_json(report)["control_selection_sha256"] == control_hashes:
                print(f"Reusing completed comparison: {report}", flush=True)
                return
        evaluations = {}
        for name, (folder, control_lock, _, options) in controls.items():
            records = []
            for seed in baseline.SEEDS:
                entry = control_lock["selected"][str(seed)]
                result = baseline.evaluate_ckpt(
                    str(folder / entry["evaluation_weights"]), str(csv_path), str(coco),
                    split="test", final_breakdown=True, model_options=options, entrance_breakdown=True,
                )
                records.append({"seed": seed, "selected_epoch": entry["epoch"], **result})
            evaluations[name] = records
        evaluations["rgb_svh"] = candidate
        write_comparison(output, condition, evaluations, reference_hash, control_hashes)
        print(f"Paired results: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="One or more conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Verify shared inputs and controls without training")
    args = parser.parse_args()
    choices = set(args.condition or ("all",))
    if "all" in choices and len(choices) > 1:
        parser.error("Use all on its own, or list the individual conditions")
    conditions = [c for c in baseline.CONDITIONS if "all" in choices or c in choices]
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workspace = args.workspace.resolve()
    default_data = workspace / "data"
    if not default_data.is_dir():
        default_data = workspace.parent / "SparseCompletion_data"
    rows, coco, dataset = baseline.final_inputs((args.data_root or default_data).resolve())
    local = workspace / ".local"
    reference_file = local / baseline.RESULTS.name / "selection_lock.json"
    reference = baseline.read_json(reference_file)["reference_validation_mean"]
    reference_hash = baseline.digest(reference_file)
    has_pseudo = any(c.startswith("pseudo/") for c in conditions)
    teacher_rows, teacher_hash = teacher_manifest(rows, grid=local / baseline.GRID.name) if has_pseudo else (None, None)

    experiments = []
    for condition in conditions:
        source, order = condition.split("/")
        uses_teacher = source == "pseudo"
        effective = teacher_rows if uses_teacher else rows
        settings = dict(depth_source=source, kpt_order=order, import_commit=IMPORT_REVISION,
                        model_options=CONTROL_OPTIONS, reference_lock_sha256=reference_hash,
                        teacher_coverage_sha256=teacher_hash if uses_teacher else None)
        csv_hash = sha256(baseline.csv_data(effective)).hexdigest()
        slug = condition.replace("/", "_")
        control = local / CONTROL_RUN / slug
        lock, control_hash = check_control(control, csv_hash, dataset, settings, reference, CONTROL_REVISION)
        controls = {"rgb": (control, lock, control_hash, CONTROL_OPTIONS)}
        sv = local / SV_RUN / slug
        if (sv / "test_summary.json").is_file():
            sv_settings = {**settings, "model_options": SV_OPTIONS, "control_revision": CONTROL_REVISION,
                           "control_selection_sha256": control_hash}
            sv_lock, sv_hash = check_control(sv, csv_hash, dataset, sv_settings, reference, SV_REVISION)
            controls["rgb_sv"] = (sv, sv_lock, sv_hash, SV_OPTIONS)
        output = local / EXPERIMENT / slug
        print(json.dumps(dict(condition=condition, controls={name: str(spec[0]) for name, spec in controls.items()},
                              output=str(output),
                              seeds=baseline.SEEDS, epochs=baseline.EPOCHS, precision="FP32",
                              batch_size=baseline.BASE_CFG["batch_size"], split_sizes=baseline.SPLIT_SIZES,
                              model_options=MODEL_OPTIONS,
                              candidate_completed=(output / "test_summary.json").is_file(),
                              cuda_available=torch.cuda.is_available())), flush=True)
        experiments.append((output, controls, effective, coco, dataset, settings, reference))

    if not args.verify:
        for experiment in experiments:
            run_condition(*experiment)


if __name__ == "__main__":
    main()
