"""Train the integrated v2 selection against the original and v1 archives."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from filelock import FileLock
import torch

from aux_ablation import VARIANTS, teacher_manifest
from depth_near_range import NEAR_RANGE, matched_control, write_paired_comparison
from encoder_comparison import (
    add_condition_argument, choose_conditions, control_rows_with_diagnostics, workspace_paths,
)
import final_baseline as baseline
from integrated_multitask import GEOMETRY_WEIGHTS as V1_GEOMETRY, evaluate_external, run_tflite
from model import MultiTaskNet
from signal_calibration import control_precision, evaluate_calibration
from signal_imvisible import EXTERNAL_PER_CLASS, EXTERNAL_WEIGHT, ExternalSignalTraining, external_inputs


BRANCH = "2026-12-12-integrated-multitask-v2"
EXPERIMENT = "integrated_multitask_v2"
PROFILE = "integrated-v2"
IMPORTED = "imported-standard"
PREVIOUS = "integrated-standard-v1"
MODEL_OPTIONS = {**VARIANTS["bbox-only"], "depth_decoder": "standard"}
GEOMETRY = {"angle": 0.1}
OWN_START = 0
EXTERNAL_START = 5


@dataclass(frozen=True)
class Integration:
    branch: str
    experiment: str
    profile: str
    model_options: dict
    geometry: dict


V2 = Integration(BRANCH, EXPERIMENT, PROFILE, MODEL_OPTIONS, GEOMETRY)


@dataclass
class Archive:
    folder: Path
    manifest: Path
    options: dict
    results: list
    lock: dict

    def identity(self):
        return {
            "folder": str(self.folder),
            "selection_sha256": baseline.digest(self.folder / "selection_lock.json"),
            "test_sha256": baseline.digest(self.folder / "test_results.csv"),
        }


def read_archive(folder, condition, reference_hash, *, manifest=None, is_reference=False, **expected):
    manifest = manifest or folder / "final_dataset.csv"
    protocol = baseline.read_json(manifest.with_name("protocol.json"))
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(manifest) != protocol["effective_csv_sha256"]):
        raise ValueError(f"Saved comparison uses a different dataset or protocol: {folder}")
    lock_path = folder / "selection_lock.json"
    lock = baseline.read_json(lock_path)
    actual_ref = baseline.digest(lock_path) if is_reference else lock.get("imported_reference_lock_sha256")
    if actual_ref != reference_hash:
        raise ValueError(f"Saved comparison uses a different validation reference: {folder}")
    rows = baseline.checked_test_results(folder, condition, lock)
    return Archive(folder, manifest, protocol.get("model_options") or {}, rows, lock)


def load_archives(local, condition, main_control, reference_hash, external_identity, *, compare_v2=False):
    control_folder, control_test, control_lock = main_control
    control_protocol = baseline.read_json(control_folder / "protocol.json")
    common = {key: control_protocol[key] for key in ("dataset", "seeds", "epochs", "precision", "batch_size",
                                                     "torch_version")}
    matched = {**common, **{key: control_protocol.get(key) for key in (
        "depth_source", "kpt_order", "effective_csv_sha256", "reference_lock_sha256", "teacher_coverage_sha256",
    )}}
    slug = condition.replace("/", "_")
    if condition == "gt/raw":
        imported = read_archive(local / baseline.RESULTS.name, condition, reference_hash, is_reference=True,
                                **common, depth_source="gt", kpt_order="raw",
                                effective_csv_sha256=control_protocol["effective_csv_sha256"])
    else:
        grid = local / baseline.GRID.name
        imported = read_archive(grid / slug, condition, reference_hash, manifest=grid / "final_dataset.csv",
                                **common, reference_lock_sha256=reference_hash)
    archives = {
        IMPORTED: imported,
        "main-only": Archive(control_folder, control_folder / "final_dataset.csv",
                             VARIANTS["main-only"], control_test, control_lock),
        "bbox-only": read_archive(local / "auxiliary_task_ablation_v1" / "bbox-only" / slug,
                                  condition, reference_hash, **matched, model_options=VARIANTS["bbox-only"]),
    }
    previous = local / "integrated_multitask_v1" / slug / "integrated-standard"
    if (previous / "test_summary.json").is_file():
        archives[PREVIOUS] = read_archive(
            previous, condition, reference_hash, **matched,
            model_options=VARIANTS["main-only"], geometry_weights=V1_GEOMETRY, near_depth_range=list(NEAR_RANGE),
            detection_start_epoch=baseline.BASE_CFG["detection_start_epoch"], external=external_identity,
            external_per_class=EXTERNAL_PER_CLASS, external_weight=EXTERNAL_WEIGHT,
        )
    if compare_v2:
        folder = local / V2.experiment / slug / V2.profile
        if (folder / "test_summary.json").is_file():
            archives[V2.profile] = read_archive(
                folder, condition, reference_hash, **matched,
                model_options=V2.model_options, geometry_weights=V2.geometry, near_depth_range=list(NEAR_RANGE),
                detection_start_epoch=OWN_START, external_signal_start_epoch=EXTERNAL_START,
                external=external_identity, external_per_class=EXTERNAL_PER_CLASS, external_weight=EXTERNAL_WEIGHT,
            )
        elif condition == "gt/raw":
            raise FileNotFoundError(f"The primary GT/raw comparison requires the completed V2: {folder}")
    lightweight = local / "depth_lightweight_v1" / slug / "lightweight"
    if (lightweight / "test_summary.json").is_file():
        archives["depth-lightweight-only"] = read_archive(
            lightweight, condition, reference_hash, **matched,
            model_options={**VARIANTS["main-only"], "depth_decoder": "lightweight"},
        )
    return archives


def run_condition(output, condition, rows, coco, dataset, reference, reference_hash, teacher_hash, external, archives,
                  *, integration=V2):
    profile = integration.profile
    options = integration.model_options
    geometry = integration.geometry
    folder = output / profile
    source, order = condition.split("/")
    train_images, test_images, identity = external
    archive_ids = {name: archive.identity() for name, archive in archives.items()}
    sources = tuple(dict.fromkeys((f"{integration.experiment}.py", "integrated_multitask_v2.py",
                                   "geometry_supervision.py", "signal_imvisible.py", "entrance_depth.py")))
    csv_path = baseline.prepare_run(
        folder, rows, dataset,
        extra_sources=sources,
        depth_source=source, kpt_order=order, model_options=options, geometry_weights=geometry,
        near_depth_range=list(NEAR_RANGE), detection_start_epoch=OWN_START, external_signal_start_epoch=EXTERNAL_START,
        teacher_coverage_sha256=teacher_hash, reference_lock_sha256=reference_hash,
        external=identity, external_per_class=EXTERNAL_PER_CLASS, external_weight=EXTERNAL_WEIGHT,
    )
    if (folder / "test_summary.json").is_file():
        print(f"Reusing completed {profile} | {condition}", flush=True)
    else:
        steps = baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]
        runs = {}
        for seed in baseline.SEEDS:
            signal = ExternalSignalTraining(train_images, steps, seed)
            runs[seed] = baseline.train_seed(
                seed, csv_path, coco, output_root=folder, depth_source=source, kpt_order=order,
                model_options=options, geometry_weights=geometry, near_depth_range=list(NEAR_RANGE),
                detection_start_epoch=OWN_START, external_signal_start_epoch=EXTERNAL_START, external_signal=signal,
            )
            del signal
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=reference_hash, model_options=options, entrance_breakdown=True,
                          angle_length_breakdown=True)
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock.get("imported_reference_lock_sha256") != reference_hash:
        raise ValueError(f"Different validation reference: {folder}")
    trained = baseline.checked_test_results(folder, condition, lock)
    evaluate_external(folder, lock, test_images, options)
    control = archives["main-only"]
    precision = control_precision(control.folder, control.lock, baseline.SPLIT_SIZES["val"])
    evaluate_calibration(folder, csv_path, coco, condition, lock, trained, options, precision)
    groups = {}
    for name, archive in archives.items():
        if name == V2.profile:
            groups[name] = archive.results
            continue
        cache = output / "archived_diagnostics" / name
        cache.mkdir(parents=True, exist_ok=True)
        groups[name] = control_rows_with_diagnostics(
            cache, archive.folder, archive.results, archive.lock, coco,
            csv_path=archive.manifest, model_options=archive.options,
        )
    groups[profile] = trained
    baseline.write_json(output / "archived_controls.json", archive_ids)
    write_paired_comparison(output, condition, groups, reference_hash, control_profile=IMPORTED)
    for control_name, directory_name in ((PREVIOUS, "vs-integrated-v1"), (V2.profile, "vs-integrated-v2")):
        if control_name in archives:
            pair = output / "effects" / directory_name
            pair.mkdir(parents=True, exist_ok=True)
            write_paired_comparison(pair, condition, {control_name: groups[control_name], profile: trained},
                                    reference_hash, control_profile=control_name)


def main(integration=V2):
    parser = argparse.ArgumentParser(description="Train the integrated multitask model against matched archives.")
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path, help="Shared final and ImVisible data directory")
    add_condition_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify the matched experiment without training")
    mode.add_argument("--tflite", action="store_true", help="Export and evaluate selected checkpoints")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4, help="TFLite evaluation workers")
    args = parser.parse_args()
    if args.export_only and not args.tflite:
        parser.error("--export-only requires --tflite")
    conditions = choose_conditions(parser, args.condition)
    local, data = workspace_paths(args)
    if args.tflite:
        run_tflite(local, data, (integration.profile,), conditions, args.workers, args.export_only,
                   branch=integration.branch, experiment=integration.experiment)
        return

    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    external = external_inputs(data, rows)
    inputs = {"gt": (rows, None)}
    if any(condition.startswith("pseudo/") for condition in conditions):
        inputs["pseudo"] = teacher_manifest(rows, grid=local / baseline.GRID.name)
    archives = {}
    for condition in conditions:
        run_rows, teacher_hash = inputs[condition.split("/")[0]]
        control = matched_control(condition, run_rows, dataset, reference_hash, teacher_hash,
                                  archive=local / "auxiliary_task_ablation_v1")
        archives[condition] = load_archives(local, condition, control, reference_hash, external[2],
                                            compare_v2=integration != V2)
    root = local / integration.experiment
    if args.verify:
        model = MultiTaskNet(pretrained=False, **integration.model_options)
        print(json.dumps({
            "conditions": conditions, "profile": integration.profile,
            "new_runs_if_untrained": len(conditions) * len(baseline.SEEDS),
            "seeds": baseline.SEEDS, "epochs": baseline.EPOCHS, "batch_size": baseline.BASE_CFG["batch_size"],
            "precision": "FP32 (TF32 disabled)", "split_sizes": baseline.SPLIT_SIZES,
            "model_options": integration.model_options, "parameters": sum(p.numel() for p in model.parameters()),
            "geometry_weights": integration.geometry, "near_depth_range": NEAR_RANGE, "first_joint_epoch": OWN_START + 1,
            "first_external_signal_epoch": EXTERNAL_START + 1, "external_per_class": EXTERNAL_PER_CLASS,
            "external_weight": EXTERNAL_WEIGHT, "comparison_archives": {name: list(value) for name, value in archives.items()},
            "reference_sha256": reference_hash, "cuda_available": torch.cuda.is_available(), "output": str(root),
        }, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "run.lock"), timeout=0):
        for condition in conditions:
            run_rows, teacher_hash = inputs[condition.split("/")[0]]
            run_condition(root / condition.replace("/", "_"), condition, run_rows, coco, dataset, reference,
                          reference_hash, teacher_hash, external, archives[condition], integration=integration)


if __name__ == "__main__":
    main()
