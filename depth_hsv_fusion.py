"""Compare RGB main-only with saturation/value fusion in the depth decoder."""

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
EXPERIMENT = "depth_hsv_fusion_v1"
CONTROL_OPTIONS = VARIANTS["main-only"]
MODEL_OPTIONS = {**CONTROL_OPTIONS, "depth_sv_fusion": True}
SOURCES = ("aux_ablation.py", "entrance_evaluation.py", "depth_hsv_fusion.py")
METRICS = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE", *ENTRANCE_METRICS)
ENTRANCE_COUNTS = ("entrance_2-5m_count", "entrance_2-5m_gt_position_count")


def check_control(folder, csv_hash, dataset, settings, reference):
    expected = dict(**settings, dataset=dataset, effective_csv_sha256=csv_hash,
                    torch_version=str(torch.__version__), seeds=list(baseline.SEEDS),
                    epochs=baseline.EPOCHS, batch_size=baseline.BASE_CFG["batch_size"], precision="FP32")
    protocol = baseline.read_json(folder / "protocol.json")
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(folder / "final_dataset.csv") != csv_hash):
        raise ValueError(f"The saved RGB main-only protocol differs: {folder}")
    for name, stored in protocol["source_sha256"].items():
        content = subprocess.check_output(
            ["git", "show", f"{CONTROL_REVISION}:{name}"], cwd=baseline.ROOT,
        ).replace(b"\r\n", b"\n")
        if stored not in {sha256(content).hexdigest(), sha256(content.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"The RGB main-only source differs: {name}")
    lock_path = folder / "selection_lock.json"
    lock = baseline.read_json(lock_path)
    if (lock["imported_reference_lock_sha256"] != settings["reference_lock_sha256"]
            or lock["reference_validation_mean"] != reference):
        raise ValueError(f"The RGB main-only validation reference differs: {folder}")
    condition = f'{settings["depth_source"]}/{settings["kpt_order"]}'
    baseline.checked_test_results(folder, condition, lock)
    return lock, baseline.digest(lock_path)


def write_comparison(output, condition, rgb, rgb_sv, settings, control_hash):
    rows = []
    for before, after in zip(rgb, rgb_sv, strict=True):
        if before["seed"] != after["seed"] or before[ENTRANCE_COUNTS[0]] != int(after[ENTRANCE_COUNTS[0]]):
            raise ValueError("RGB and RGB+SV used different seeds or entrance targets")
        row = dict(seed=int(after["seed"]), rgb_epoch=int(before["selected_epoch"]),
                   rgb_sv_epoch=int(after["selected_epoch"]))
        for key in ENTRANCE_COUNTS:
            row.update({f"rgb_{key}": int(before[key]), f"rgb_sv_{key}": int(after[key])})
        for key in METRICS:
            a = float(before[key]) if before[key] not in ("", None) else None
            b = float(after[key]) if after[key] not in ("", None) else None
            a = a if a is not None and isfinite(a) else None
            b = b if b is not None and isfinite(b) else None
            row.update({f"rgb_{key}": a, f"rgb_sv_{key}": b,
                        f"delta_{key}": b - a if a is not None and b is not None else None})
        rows.append(row)

    summary = {}
    for key in METRICS:
        if any(row[f"delta_{key}"] is None for row in rows):
            summary[key] = None
            continue
        deltas = [row[f"delta_{key}"] for row in rows]
        summary[key] = dict(rgb=mean(row[f"rgb_{key}"] for row in rows),
                            rgb_sv=mean(row[f"rgb_sv_{key}"] for row in rows),
                            paired_delta_mean=mean(deltas), paired_delta_sd=stdev(deltas))
    table = output / "comparison.csv.tmp"
    table.write_bytes(baseline.csv_data(rows))
    table.replace(output / "comparison.csv")
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, control_revision=CONTROL_REVISION, control=CONTROL_RUN,
        model_options=MODEL_OPTIONS, delta="rgb_sv_minus_rgb", reference_lock_sha256=settings["reference_lock_sha256"],
        control_selection_sha256=control_hash, dataset_id=baseline.DATASET_ID,
        test_images=baseline.SPLIT_SIZES["test"], seeds=baseline.SEEDS, metrics=summary,
    ))


def run_condition(output, control, control_lock, control_hash, rows, coco, dataset, settings, reference):
    condition = f'{settings["depth_source"]}/{settings["kpt_order"]}'
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=SOURCES, **{**settings, "model_options": MODEL_OPTIONS},
            control_revision=CONTROL_REVISION, control_selection_sha256=control_hash,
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
            raise ValueError(f"RGB+SV weights use a different validation reference: {condition}")
        rgb_sv = baseline.checked_test_results(output, condition, lock)
        report = output / "comparison.json"
        if report.is_file() and (output / "comparison.csv").is_file():
            print(f"Reusing completed comparison: {report}", flush=True)
            return
        rgb = []
        for seed in baseline.SEEDS:
            entry = control_lock["selected"][str(seed)]
            result = baseline.evaluate_ckpt(
                str(control / entry["evaluation_weights"]), str(csv_path), str(coco),
                split="test", final_breakdown=True, model_options=CONTROL_OPTIONS, entrance_breakdown=True,
            )
            rgb.append({"seed": str(seed), "selected_epoch": entry["epoch"], **result})
        write_comparison(output, condition, rgb, rgb_sv, settings, control_hash)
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
        lock, control_hash = check_control(control, csv_hash, dataset, settings, reference)
        output = local / EXPERIMENT / slug
        print(json.dumps(dict(condition=condition, control=str(control), output=str(output),
                              seeds=baseline.SEEDS, epochs=baseline.EPOCHS, precision="FP32",
                              batch_size=baseline.BASE_CFG["batch_size"], split_sizes=baseline.SPLIT_SIZES,
                              model_options=MODEL_OPTIONS,
                              candidate_completed=(output / "test_summary.json").is_file(),
                              cuda_available=torch.cuda.is_available())), flush=True)
        experiments.append((output, control, lock, control_hash, effective, coco, dataset, settings, reference))

    if not args.verify:
        for experiment in experiments:
            run_condition(*experiment)


if __name__ == "__main__":
    main()
