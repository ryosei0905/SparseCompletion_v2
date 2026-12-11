"""Integrate the matched geometry, near-depth, signal and decoder experiments."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch.utils.data import DataLoader

from aux_ablation import teacher_manifest
from depth_near_range import MODEL_OPTIONS, NEAR_RANGE, matched_control, write_paired_comparison
from encoder_comparison import (
    add_condition_argument, check_control_configuration, choose_conditions,
    control_rows_with_diagnostics, workspace_paths,
)
import final_baseline as baseline
from model import MultiTaskNet
from signal_calibration import control_precision, evaluate_calibration
from signal_imvisible import EXTERNAL_PER_CLASS, EXTERNAL_WEIGHT, ExternalSignalTraining, evaluate_signal, external_inputs


BRANCH = "2026-12-11-integrated-multitask-v1"
EXPERIMENT = "integrated_multitask_v1"
GEOMETRY_WEIGHTS = {"midpoint": 1.0, "angle": 0.1}
ARCHIVED_ARMS = {
    "midpoint-angle-only": ("angle_four_point_main_only_v1", "midpoint-angle",
                            {"geometry_weights": GEOMETRY_WEIGHTS}),
    "near-2x-only": ("depth_near_range_v1", "near-2x", {"near_depth_range": list(NEAR_RANGE)}),
}
PROFILES = {
    "geometry-depth": {"external_signal": False, "depth_decoder": "standard"},
    "integrated-standard": {"external_signal": True, "depth_decoder": "standard"},
    "integrated-lightweight": {"external_signal": True, "depth_decoder": "lightweight"},
}


def choose_profiles(parser, requested):
    if not requested or requested == ["all"]:
        return tuple(PROFILES)
    if "all" in requested:
        parser.error("Use --profile all on its own or list individual profiles")
    return tuple(profile for profile in PROFILES if profile in requested)


def options_for(profile):
    decoder = PROFILES[profile]["depth_decoder"]
    return MODEL_OPTIONS if decoder == "standard" else {**MODEL_OPTIONS, "depth_decoder": decoder}


def archived_comparisons(local, condition, control_folder, coco, reference_hash):
    control_protocol = baseline.read_json(control_folder / "protocol.json")
    shared = ("dataset", "seeds", "epochs", "precision", "batch_size", "effective_csv_sha256",
              "torch_version", "depth_source", "kpt_order", "model_options", "reference_lock_sha256",
              "teacher_coverage_sha256")
    expected = {key: control_protocol.get(key) for key in shared}
    slug = condition.replace("/", "_")
    archives = {}
    for name, (study, arm, settings) in ARCHIVED_ARMS.items():
        folder = local / study / slug / arm
        if not (folder / "test_summary.json").is_file():
            continue
        protocol = baseline.read_json(folder / "protocol.json")
        if any(protocol.get(key) != value for key, value in {**expected, **settings}.items()):
            raise ValueError(f"Single-change comparison does not match the training protocol: {folder}")
        check_control_configuration(folder, coco, condition, **settings)
        lock = baseline.read_json(folder / "selection_lock.json")
        if lock.get("imported_reference_lock_sha256") != reference_hash:
            raise ValueError(f"Single-change comparison used a different validation reference: {folder}")
        archives[name] = (folder, baseline.checked_test_results(folder, condition, lock), lock)
    return archives


def evaluate_external(folder, lock, test_images, options):
    output = folder / "external_test_results.csv"
    epochs = [(seed, lock["selected"][str(seed)]["epoch"]) for seed in baseline.SEEDS]
    if output.is_file():
        stored = baseline.read_rows(output)
        if [(int(row["seed"]), int(row["selected_epoch"])) for row in stored] != epochs:
            raise ValueError(f"ImVisible evaluation does not match the selected checkpoints: {output}")
        return
    device = baseline.BASE_CFG["device"]
    loader = DataLoader(test_images, batch_size=8, num_workers=2, persistent_workers=True)
    model = MultiTaskNet(pretrained=False, max_objects=baseline.BASE_CFG["max_objects"], **options).to(device).eval()
    rows = []
    for seed, epoch in epochs:
        entry = lock["selected"][str(seed)]
        model.load_state_dict(torch.load(folder / entry["evaluation_weights"], map_location=device, weights_only=True))
        rows.append(dict(seed=seed, selected_epoch=epoch, **evaluate_signal(model, loader, device)))
    temporary = output.with_suffix(".tmp")
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output)


def run_condition(output, condition, selected, rows, coco, dataset, control, reference, reference_hash,
                  teacher_hash, external, archives):
    source, order = condition.split("/")
    train_images, test_images, external_identity = external
    control_folder, control_test, control_lock = control
    groups = {"main-only": control_rows_with_diagnostics(output, control_folder, control_test, control_lock, coco)}
    for name, (folder, result, lock) in archives.items():
        cache = output / "archived_diagnostics" / name
        cache.mkdir(parents=True, exist_ok=True)
        groups[name] = control_rows_with_diagnostics(cache, folder, result, lock, coco)
    target_precision = control_precision(control_folder, control_lock, baseline.SPLIT_SIZES["val"])
    baseline.write_json(output / "archived_controls.json", {
        "available": {name: {"folder": str(folder),
                            "selection_sha256": baseline.digest(folder / "selection_lock.json")}
                      for name, (folder, _, _) in archives.items()},
        "unavailable": [name for name in ARCHIVED_ARMS if name not in archives],
    })
    steps = baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]
    for name, setup in PROFILES.items():
        folder = output / name
        completed = (folder / "test_summary.json").is_file()
        if name not in selected and not completed:
            continue
        options = options_for(name)
        extra_training = setup["external_signal"]
        csv_path = baseline.prepare_run(
            folder, rows, dataset,
            extra_sources=("integrated_multitask.py", "geometry_supervision.py", "signal_imvisible.py",
                           "entrance_depth.py"),
            depth_source=source, kpt_order=order, model_options=options, geometry_weights=GEOMETRY_WEIGHTS,
            near_depth_range=list(NEAR_RANGE), detection_start_epoch=baseline.BASE_CFG["detection_start_epoch"],
            teacher_coverage_sha256=teacher_hash, reference_lock_sha256=reference_hash,
            control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
            control_test_sha256=baseline.digest(control_folder / "test_results.csv"),
            external=external_identity, external_per_class=EXTERNAL_PER_CLASS if extra_training else None,
            external_weight=EXTERNAL_WEIGHT if extra_training else None,
        )
        if completed:
            print(f"Reusing completed {name} | {condition}", flush=True)
        else:
            print(f"Training {name} | {condition}", flush=True)
            runs = {}
            for seed in baseline.SEEDS:
                extra = ExternalSignalTraining(train_images, steps, seed) if extra_training else None
                runs[seed] = baseline.train_seed(
                    seed, csv_path, coco, output_root=folder, depth_source=source, kpt_order=order,
                    model_options=options, geometry_weights=GEOMETRY_WEIGHTS, near_depth_range=list(NEAR_RANGE),
                    external_signal=extra,
                )
                del extra
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, model_options=options, entrance_breakdown=True,
                              angle_length_breakdown=True)
        lock = baseline.read_json(folder / "selection_lock.json")
        if lock.get("imported_reference_lock_sha256") != reference_hash:
            raise ValueError(f"Different validation reference: {folder}")
        groups[name] = baseline.checked_test_results(folder, condition, lock)
        evaluate_external(folder, lock, test_images, options)
        if extra_training:
            evaluate_calibration(folder, csv_path, coco, condition, lock, groups[name], options, target_precision)
        write_paired_comparison(output, condition, groups, reference_hash, control_profile="main-only")

    for control_name, treatment in (
        ("midpoint-angle-only", "geometry-depth"),
        ("near-2x-only", "geometry-depth"),
        ("geometry-depth", "integrated-standard"),
        ("integrated-standard", "integrated-lightweight"),
    ):
        if control_name in groups and treatment in groups:
            pair_name = f"{treatment}_vs_{control_name}" if treatment == "geometry-depth" else treatment
            pair = output / "effects" / pair_name
            pair.mkdir(parents=True, exist_ok=True)
            write_paired_comparison(pair, condition, {name: groups[name] for name in (control_name, treatment)},
                                    reference_hash, control_profile=control_name)


def run_tflite(local, data, profiles, conditions, workers, export_only, *, branch=BRANCH, experiment=EXPERIMENT):
    root = local / experiment
    for profile in profiles:
        for condition in conditions:
            folder = root / condition.replace("/", "_") / profile
            if not (folder / "test_summary.json").is_file() or not (folder / "external_test_results.csv").is_file():
                raise ValueError(f"Complete {condition} / {profile} before conversion: {folder}")
            lock = baseline.read_json(folder / "selection_lock.json")
            baseline.checked_test_results(folder, condition, lock)
    default = Path.home() / "anaconda3/envs/sparsecompletion-v5-convert/python.exe"
    python = Path(os.environ.get("SPARSECOMPLETION_CONVERTER", default)).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"TFLite conversion Python not found: {python}")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(python.parent), str(python.parent / "Library" / "bin"),
                                   str(python.parent / "Scripts"), env.get("PATH", "")))
    selectors = ["--branch", branch, "--local", str(local), "--condition", *conditions]
    with FileLock(str(root / "tflite.lock"), timeout=0):
        for profile in profiles:
            exports = root / "tflite" / profile
            subprocess.run([str(python), "-u", "export_branch_tflite.py", *selectors, "--profile", profile,
                            "--output", str(exports), "--workers", str(min(workers, 2))],
                           check=True, env=env, cwd=baseline.ROOT)
            if not export_only:
                subprocess.run([str(python), "-u", "evaluate_branch_tflite.py", *selectors,
                                "--data-root", str(data), "--exports", str(exports),
                                "--output", str(root / "tflite_test" / profile), "--workers", str(workers),
                                "--cache", str(local / "tflite_test" / ".test_cache")],
                               check=True, env=env, cwd=baseline.ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path, help="Shared final and ImVisible data directory")
    add_condition_argument(parser)
    parser.add_argument("--profile", nargs="+", action="extend", choices=(*PROFILES, "all"),
                        help="Select one or more integration stages (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check inputs, archives and run plan without training")
    mode.add_argument("--tflite", action="store_true", help="Export selected checkpoints to FP32 and FP16 and evaluate")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4, help="TFLite evaluation workers")
    args = parser.parse_args()
    if args.export_only and not args.tflite:
        parser.error("--export-only requires --tflite")
    profiles = choose_profiles(parser, args.profile)
    conditions = choose_conditions(parser, args.condition)
    local, data = workspace_paths(args)
    if args.tflite:
        run_tflite(local, data, profiles, conditions, args.workers, args.export_only)
        return

    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    inputs = {"gt": (rows, None)}
    if any(c.startswith("pseudo/") for c in conditions):
        inputs["pseudo"] = teacher_manifest(rows, grid=local / baseline.GRID.name)
    controls, archives = {}, {}
    for condition in conditions:
        run_rows, teacher_hash = inputs[condition.split("/")[0]]
        controls[condition] = matched_control(condition, run_rows, dataset, reference_hash, teacher_hash,
                                              archive=local / "auxiliary_task_ablation_v1")
        check_control_configuration(controls[condition][0], coco, condition)
        archives[condition] = archived_comparisons(local, condition, controls[condition][0], coco, reference_hash)
    external = external_inputs(data, rows)
    root = local / EXPERIMENT
    if args.verify:
        parameters = {}
        for name in profiles:
            model = MultiTaskNet(pretrained=False, **options_for(name))
            parameters[name] = sum(p.numel() for p in model.parameters())
        print(json.dumps({
            "conditions": conditions, "profiles": profiles, "split_sizes": baseline.SPLIT_SIZES,
            "new_runs_if_untrained": len(conditions) * len(profiles) * len(baseline.SEEDS),
            "seeds": baseline.SEEDS, "epochs_per_run": baseline.EPOCHS, "precision": "FP32 (TF32 disabled)",
            "batch_size": baseline.BASE_CFG["batch_size"], "near_depth_range": NEAR_RANGE,
            "geometry_weights": GEOMETRY_WEIGHTS, "external": external[2], "external_per_class": EXTERNAL_PER_CLASS,
            "external_weight": EXTERNAL_WEIGHT, "parameters": parameters, "reference_sha256": reference_hash,
            "archived_comparisons": {condition: list(archives[condition]) for condition in conditions},
            "cuda_available": torch.cuda.is_available(), "output": str(root),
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
            folder = root / condition.replace("/", "_")
            folder.mkdir(exist_ok=True)
            run_rows, teacher_hash = inputs[condition.split("/")[0]]
            run_condition(folder, condition, profiles, run_rows, coco, dataset, controls[condition],
                          reference, reference_hash, teacher_hash, external, archives[condition])


if __name__ == "__main__":
    main()
