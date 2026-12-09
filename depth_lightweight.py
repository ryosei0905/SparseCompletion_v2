"""Train the lightweight decoder under uniform depth supervision and reuse matched results."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from aux_ablation import teacher_manifest
from depth_near_range import MODEL_OPTIONS, matched_control, write_comparison
import final_baseline as baseline
from model import MultiTaskNet


MODELS = {
    "standard": MODEL_OPTIONS,
    "lightweight": {**MODEL_OPTIONS, "depth_decoder": "lightweight"},
}
OUTPUT = baseline.ROOT / ".local/depth_lightweight_v1"
NEAR_RESULTS = baseline.ROOT / ".local/depth_near_range_v1"


def model_sizes():
    return {name: {
        "parameters": sum(p.numel() for p in MultiTaskNet(pretrained=False, **options).parameters()),
    } for name, options in MODELS.items()}


def prepare_lightweight(condition, rows, dataset, control_folder, reference_hash, teacher_hash):
    source, order = condition.split("/")
    folder = OUTPUT / condition.replace("/", "_") / "lightweight"
    csv_path = baseline.prepare_run(
        folder, rows, dataset,
        extra_sources=("aux_ablation.py", "depth_near_range.py", "entrance_depth.py", "depth_lightweight.py"),
        depth_source=source, kpt_order=order, model_options=MODELS["lightweight"],
        reference_lock_sha256=reference_hash, teacher_coverage_sha256=teacher_hash,
        control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
        control_test_sha256=baseline.digest(control_folder / "test_results.csv"),
    )
    return folder, csv_path


def saved_standard_rows(condition, folder, original):
    """Attach an archived entrance comparison only when its control files match."""
    archive = NEAR_RESULTS / condition.replace("/", "_")
    cache = archive / "control_entrance.json"
    protocol = archive / "near-2x/protocol.json"
    if cache.is_file() and protocol.is_file():
        record = baseline.read_json(protocol)
        if (record.get("control_selection_sha256") == baseline.digest(folder / "selection_lock.json")
                and record.get("control_test_sha256") == baseline.digest(folder / "test_results.csv")):
            diagnostics = baseline.read_json(cache)
            if set(diagnostics) == {str(row["seed"]) for row in original}:
                return [{**row, **diagnostics[str(row["seed"])]} for row in original]
    return original


def compare(condition, rows, coco, dataset, control, reference, reference_hash, teacher_hash, sizes):
    source, order = condition.split("/")
    control_folder, original, control_lock = control
    folder, csv_path = prepare_lightweight(condition, rows, dataset, control_folder, reference_hash, teacher_hash)
    options = MODELS["lightweight"]
    if (folder / "test_summary.json").is_file():
        print(f"Reusing completed lightweight | {condition}", flush=True)
    else:
        print(f"Training lightweight | {condition} | uniform depth", flush=True)
        runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder, depth_source=source,
                                         kpt_order=order, model_options=options) for seed in baseline.SEEDS}
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=reference_hash, model_options=options, entrance_breakdown=True)
    light_lock = baseline.read_json(folder / "selection_lock.json")
    lightweight = baseline.checked_test_results(folder, condition, light_lock)
    standard = saved_standard_rows(condition, control_folder, original)
    write_comparison(folder.parent, condition, standard, lightweight, reference_hash,
                     profile="lightweight", control_profile="standard")

    sizes_by_model = {}
    for name, directory, selection in (("standard", control_folder, control_lock), ("lightweight", folder, light_lock)):
        sizes_by_model[name] = {
            **sizes[name],
            "selected_checkpoint_bytes": {
                seed: (directory / item["evaluation_weights"]).stat().st_size
                for seed, item in selection["selected"].items()
            },
        }
    baseline.write_json(folder.parent / "model_sizes.json", sizes_by_model)


def export_models(conditions, seed, inputs, coco, dataset, controls, reference_hash):
    default = Path.home() / "anaconda3/envs/sparsecompletion-v5-convert/python.exe"
    python = Path(os.environ.get("SPARSECOMPLETION_CONVERTER", default)).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Conversion Python missing: {python}. Set SPARSECOMPLETION_CONVERTER.")
    jobs = []
    for condition in conditions:
        if not (OUTPUT / condition.replace("/", "_") / "lightweight/test_summary.json").is_file():
            raise ValueError(f"Train the lightweight {condition} model before exporting")
        rows, teacher_hash = inputs[condition.split("/")[0]]
        folder, manifest = prepare_lightweight(condition, rows, dataset, controls[condition][0],
                                                reference_hash, teacher_hash)
        lock = baseline.read_json(folder / "selection_lock.json")
        baseline.checked_test_results(folder, condition, lock)
        item = lock["selected"][str(seed)]
        jobs.append((condition, folder / item["evaluation_weights"], manifest))

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(map(str, (python.parent, python.parent / "Library/bin",
                                          python.parent / "Scripts", env["PATH"])))
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    for condition, weight, manifest in jobs:
        out = OUTPUT / condition.replace("/", "_") / "tflite" / f"seed_{seed}"
        subprocess.run([str(python), str(baseline.ROOT / "depth_lightweight_export.py"),
                        "--condition", condition, "--weights", str(weight), "--manifest", str(manifest),
                        "--coco", str(coco), "--output", str(out)], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Select one or more conditions (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify inputs and the control without training")
    mode.add_argument("--export", action="store_true", help="Export selected weights as FP32 and FP16 TFLite")
    parser.add_argument("--seed", type=int, choices=baseline.SEEDS, default=None, help="Export seed (default: 42)")
    args = parser.parse_args()
    requested = set(args.condition or ("all",))
    if "all" in requested and len(requested) > 1:
        parser.error("Use --condition all on its own or list individual choices")
    if args.seed is not None and not args.export:
        parser.error("--seed is used with --export")
    conditions = tuple(condition for condition in baseline.CONDITIONS if "all" in requested or condition in requested)
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    _, reference, reference_hash = baseline.saved_baseline(dataset)
    inputs = {"gt": (rows, None)}
    if any(condition.startswith("pseudo/") for condition in conditions):
        inputs["pseudo"] = teacher_manifest(rows)
    controls = {}
    for condition in conditions:
        run_rows, teacher_hash = inputs[condition.split("/")[0]]
        controls[condition] = matched_control(condition, run_rows, dataset, reference_hash, teacher_hash)
    sizes = model_sizes()
    if args.verify:
        pending = [condition for condition in conditions
                   if not (OUTPUT / condition.replace("/", "_") / "lightweight/test_summary.json").is_file()]
        print(json.dumps({
            "dataset_id": dataset["dataset_id"], "model": "lightweight", "conditions": conditions,
            "depth_loss": "uniform SoftDelta", "training_runs": len(pending) * len(baseline.SEEDS),
            "epochs": baseline.EPOCHS, "seeds": baseline.SEEDS, "precision": "FP32",
            "batch_size": baseline.BASE_CFG["batch_size"], "model_sizes": sizes,
            "cuda_available": torch.cuda.is_available(),
        }, indent=2))
        return
    if not args.export and not torch.cuda.is_available():
        parser.error("CUDA is required for lightweight training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        if args.export:
            export_models(conditions, args.seed or baseline.SEEDS[0], inputs, coco, dataset, controls, reference_hash)
        else:
            for condition in conditions:
                run_rows, teacher_hash = inputs[condition.split("/")[0]]
                compare(condition, run_rows, coco, dataset, controls[condition], reference, reference_hash,
                        teacher_hash, sizes)


if __name__ == "__main__":
    main()
