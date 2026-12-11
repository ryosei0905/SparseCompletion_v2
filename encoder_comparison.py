"""Compare mobile encoders across the four main-only supervision conditions."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

import final_baseline as baseline
from aux_ablation import teacher_manifest
from depth_near_range import MODEL_OPTIONS, matched_control, write_paired_comparison


EXPERIMENT = "encoder_comparison_v1"
CONTROL_ENCODER = "efficientnet_b0"
ENCODERS = (
    CONTROL_ENCODER, "mobilenetv3_small_100", "mobilenetv2_100", "mobilenetv4_conv_small",
    "mobileone_s0", "tf_efficientnet_lite0",
)


def choose_encoders(requested):
    return ENCODERS if requested is None else tuple(dict.fromkeys((CONTROL_ENCODER, *requested)))


def add_condition_argument(parser):
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"),
                        help="Select one or more GT/pseudo and raw/canonical conditions (default: all)")


def choose_conditions(parser, requested):
    if not requested or requested == ["all"]:
        return baseline.CONDITIONS
    if "all" in requested:
        parser.error("Use --condition all on its own or list individual conditions")
    return tuple(condition for condition in baseline.CONDITIONS if condition in requested)


def add_encoder_arguments(parser):
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path, help="Shared final data directory")
    add_condition_argument(parser)
    parser.add_argument("--encoder", nargs="+", action="extend", choices=ENCODERS,
                        help="Select one or more encoders (default: all; B0 is always the control)")


def workspace_paths(args):
    workspace = args.workspace.resolve()
    local = workspace / ".local"
    default_data = workspace / "data"
    data = args.data_root or (default_data if default_data.is_dir() else workspace.parent / "SparseCompletion_data")
    return local, data.resolve()


def check_control_configuration(folder, coco, condition, **training_settings):
    """Verify the archived control used the same trainer settings and loss schedule."""
    ignored = {"csv_path", "coco_json", "ckpt_dir", "log_dir"}
    cfg = {key: value for key, value in baseline.BASE_CFG.items() if key not in ignored}
    source, order = condition.split("/")
    cfg.update(epochs=baseline.EPOCHS, depth_source=source, kpt_order=order, model_options=MODEL_OPTIONS)
    cfg.update(training_settings)
    name = baseline.run_name(cfg)
    input_hashes = {"csv_path": baseline.digest(folder / "final_dataset.csv"),
                    "coco_json": baseline.digest(coco)}
    start = cfg["detection_start_epoch"]
    expected_schedule = [(epoch, int(epoch >= start)) for epoch in range(baseline.EPOCHS)]
    for seed in baseline.SEEDS:
        seed_folder = folder / f"seed_{seed}"
        stored = baseline.read_json(seed_folder / f"{name}_config.json")
        old_cfg = {key: value for key, value in stored["config"].items() if key not in ignored}
        hashes = {key: stored["data_sha256"].get(stored["config"][key]) for key in input_hashes}
        schedule = [(int(row["epoch"]), int(row["det_active"]))
                    for row in baseline.read_rows(seed_folder / f"{name}.csv")]
        if old_cfg != {**cfg, "seed": seed} or hashes != input_hashes or schedule != expected_schedule:
            raise ValueError(f"The saved B0 training configuration does not match: {seed_folder}")


def control_rows_with_diagnostics(output, folder, original, lock, coco, *,
                                  csv_path=None, model_options=MODEL_OPTIONS):
    """Add entrance and length-band diagnostics to the archived B0 metrics."""
    cache = output / "control_diagnostics.json"
    csv_path = csv_path or folder / "final_dataset.csv"
    identity = {"selection_sha256": baseline.digest(folder / "selection_lock.json"),
                "test_sha256": baseline.digest(folder / "test_results.csv"),
                "csv_sha256": baseline.digest(csv_path), "model_options": model_options,
                "coco_sha256": baseline.digest(coco),
                "evaluator_sha256": baseline.digest(baseline.ROOT / "evaluate_v3.py"),
                "entrance_sha256": baseline.digest(baseline.ROOT / "entrance_depth.py")}
    stored = baseline.read_json(cache) if cache.is_file() else {}
    if stored.get("identity") != identity:
        diagnostics = {}
        for row in original:
            seed = str(row["seed"])
            path = folder / lock["selected"][seed]["evaluation_weights"]
            result = baseline.evaluate_ckpt(
                str(path), str(csv_path), str(coco), split="test",
                model_options=model_options, final_breakdown=True, entrance_breakdown=True,
                angle_length_breakdown=True,
            )
            diagnostics[seed] = {k: v for k, v in result.items() if k.startswith(("entrance_", "angle_"))}
        stored = {"identity": identity, "metrics": diagnostics}
        baseline.write_json(cache, stored)
    return [{**row, **stored["metrics"][str(row["seed"])]} for row in original]


def train_encoders(output, condition, selected, rows, coco, dataset, control, reference, reference_hash, teacher_hash):
    from timm import __version__ as timm_version

    source, order = condition.split("/")
    control_folder, original, control_lock = control
    groups = {CONTROL_ENCODER: control_rows_with_diagnostics(output, control_folder, original, control_lock, coco)}
    for encoder in ENCODERS[1:]:
        folder = output / encoder
        completed = (folder / "test_summary.json").is_file()
        if encoder not in selected and not completed:
            continue
        csv_path = baseline.prepare_run(
            folder, rows, dataset,
            extra_sources=("encoder_comparison.py", "depth_near_range.py", "aux_ablation.py", "entrance_depth.py"),
            encoder_name=encoder, timm_version=timm_version, depth_source=source, kpt_order=order,
            teacher_coverage_sha256=teacher_hash,
            model_options=MODEL_OPTIONS, detection_start_epoch=baseline.BASE_CFG["detection_start_epoch"],
            reference_lock_sha256=reference_hash,
            control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
            control_test_sha256=baseline.digest(control_folder / "test_results.csv"),
        )
        if completed:
            print(f"Reusing completed {encoder} | {condition}", flush=True)
        else:
            print(f"Training {encoder} | {condition}", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=source, kpt_order=order,
                                             model_options=MODEL_OPTIONS, encoder_name=encoder)
                    for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, model_options=MODEL_OPTIONS,
                              entrance_breakdown=True, angle_length_breakdown=True)
        lock = baseline.read_json(folder / "selection_lock.json")
        results = baseline.checked_test_results(folder, condition, lock)
        if lock.get("imported_reference_lock_sha256") != reference_hash or any(
                row["encoder"] != encoder for row in results):
            raise ValueError(f"Unexpected encoder or selection reference: {folder}")
        groups[encoder] = results
        write_paired_comparison(output, condition, groups, reference_hash, control_profile=CONTROL_ENCODER)
    if len(groups) == 1:
        write_paired_comparison(output, condition, groups, reference_hash, control_profile=CONTROL_ENCODER)


def run_tflite(local, data, args, selected, conditions):
    default = Path.home() / "anaconda3/envs/sparsecompletion-v5-convert/python.exe"
    python = Path(os.environ.get("SPARSECOMPLETION_CONVERTER", default)).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Conversion Python missing: {python}. Set SPARSECOMPLETION_CONVERTER.")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(python.parent), str(python.parent / "Library/bin"),
                                   str(python.parent / "Scripts"), env.get("PATH", "")))
    command = [str(python), "-u", str(baseline.ROOT / "encoder_tflite.py"),
               "--local", str(local), "--data-root", str(data), "--encoder", *selected,
               "--condition", *conditions, "--workers", str(args.workers)]
    if args.tflite_smoke:
        command.append("--smoke")
    if args.export_only:
        command.append("--export-only")
    subprocess.run(command, check=True, env=env, cwd=baseline.ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_encoder_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify the fixed data and the saved B0 control")
    mode.add_argument("--tflite", action="store_true", help="Export and test trained models without training")
    mode.add_argument("--tflite-smoke", action="store_true", help="Test conversion using initialized models")
    parser.add_argument("--export-only", action="store_true", help="With --tflite, skip full-test inference")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4,
                        help="TFLite full-test workers; conversion uses up to two")
    args = parser.parse_args()
    if args.export_only and not args.tflite:
        parser.error("--export-only requires --tflite")
    local, data = workspace_paths(args)
    selected = choose_encoders(args.encoder)
    conditions = choose_conditions(parser, args.condition)
    if args.tflite or args.tflite_smoke:
        run_tflite(local, data, args, selected, conditions)
        return

    rows, coco, dataset = baseline.final_inputs(data)
    _, reference, reference_hash = baseline.saved_baseline(dataset, root=local / baseline.RESULTS.name)
    inputs = {"gt": (rows, None)}
    if any(condition.startswith("pseudo/") for condition in conditions):
        inputs["pseudo"] = teacher_manifest(rows, grid=local / baseline.GRID.name)
    controls = {}
    for condition in conditions:
        run_rows, teacher_hash = inputs[condition.split("/")[0]]
        control = matched_control(condition, run_rows, dataset, reference_hash, teacher_hash,
                                  archive=local / "auxiliary_task_ablation_v1")
        check_control_configuration(control[0], coco, condition)
        controls[condition] = control
    output = local / EXPERIMENT
    if args.verify:
        from model import MultiTaskNet

        models = {}
        for encoder in selected:
            network = MultiTaskNet(encoder_name=encoder, pretrained=False, **MODEL_OPTIONS)
            strides = network.encoder.feature_info.reduction()
            if strides != [2, 4, 8, 16, 32]:
                raise ValueError(f"Unexpected feature strides for {encoder}: {strides}")
            models[encoder] = {"training_parameters": sum(p.numel() for p in network.parameters()),
                               "feature_channels": network.encoder.feature_info.channels()}
        print(json.dumps({
            "conditions": conditions, "split_sizes": baseline.SPLIT_SIZES, "models": models,
            "control_epochs": {condition: {row["seed"]: int(row["selected_epoch"]) for row in controls[condition][1]}
                               for condition in conditions},
            "new_runs_if_untrained": (len(selected) - 1) * len(conditions) * len(baseline.SEEDS),
            "seeds": baseline.SEEDS, "epochs_per_run": baseline.EPOCHS, "batch_size": baseline.BASE_CFG["batch_size"],
            "precision": "FP32 (TF32 disabled)", "first_joint_epoch": baseline.BASE_CFG["detection_start_epoch"] + 1,
            "cuda_available": torch.cuda.is_available(), "output": str(output),
        }, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        for condition in conditions:
            folder = output / condition.replace("/", "_")
            folder.mkdir(exist_ok=True)
            run_rows, teacher_hash = inputs[condition.split("/")[0]]
            train_encoders(folder, condition, selected, run_rows, coco, dataset, controls[condition],
                           reference, reference_hash, teacher_hash)


if __name__ == "__main__":
    main()
