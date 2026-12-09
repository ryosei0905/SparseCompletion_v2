"""Compare standard and lightweight depth decoders under uniform GT/raw supervision."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from depth_near_range import MODEL_OPTIONS, control_with_entrance, matched_control, write_comparison
import final_baseline as baseline
from model import MultiTaskNet


CONDITION = "gt/raw"
MODELS = {
    "standard": MODEL_OPTIONS,
    "lightweight": {**MODEL_OPTIONS, "depth_decoder": "lightweight"},
}
OUTPUT = baseline.ROOT / ".local/depth_lightweight_v1/gt_raw"


def model_sizes():
    return {name: {
        "parameters": sum(p.numel() for p in MultiTaskNet(pretrained=False, **options).parameters()),
    } for name, options in MODELS.items()}


def prepare_lightweight(rows, dataset, control_folder, reference_hash):
    folder = OUTPUT / "lightweight"
    csv_path = baseline.prepare_run(
        folder, rows, dataset,
        extra_sources=("aux_ablation.py", "depth_near_range.py", "entrance_depth.py", "depth_lightweight.py"),
        depth_source="gt", kpt_order="raw", model_options=MODELS["lightweight"],
        reference_lock_sha256=reference_hash, teacher_coverage_sha256=None,
        control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
        control_test_sha256=baseline.digest(control_folder / "test_results.csv"),
    )
    return folder, csv_path


def compare(requested, rows, coco, dataset, control, reference, reference_hash):
    control_folder, original, lock = control
    csv_path = control_folder / "final_dataset.csv"
    lightweight = []
    folder = OUTPUT / "lightweight"
    trained = (folder / "test_summary.json").is_file()
    if "lightweight" in requested or trained:
        folder, csv_path = prepare_lightweight(rows, dataset, control_folder, reference_hash)
        options = MODELS["lightweight"]
        if not trained:
            print("Training lightweight | gt/raw | uniform depth", flush=True)
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder, model_options=options)
                    for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                              reference_hash=reference_hash, model_options=options, entrance_breakdown=True)
        else:
            print("Reusing completed lightweight | gt/raw", flush=True)
        light_lock = baseline.read_json(folder / "selection_lock.json")
        lightweight = baseline.checked_test_results(folder, CONDITION, light_lock)
    print("Reusing standard | main-only gt/raw", flush=True)
    standard = control_with_entrance(OUTPUT, control_folder, original, lock, csv_path, coco)
    write_comparison(OUTPUT, CONDITION, standard, lightweight, reference_hash,
                     profile="lightweight", control_profile="standard")

    sizes = model_sizes()
    available = {"standard": (control_folder, lock)}
    if lightweight:
        available["lightweight"] = (folder, light_lock)
    for name, (directory, selection) in available.items():
        sizes[name]["selected_checkpoint_bytes"] = {
            seed: (directory / item["evaluation_weights"]).stat().st_size
            for seed, item in selection["selected"].items()
        }
    baseline.write_json(OUTPUT / "model_sizes.json", sizes)


def export_models(requested, seed, rows, coco, dataset, control, reference_hash):
    default = Path.home() / "anaconda3/envs/sparsecompletion-v5-convert/python.exe"
    python = Path(os.environ.get("SPARSECOMPLETION_CONVERTER", default)).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Conversion Python missing: {python}. Set SPARSECOMPLETION_CONVERTER.")
    control_folder, _, control_lock = control
    jobs = []
    for name in requested:
        if name == "standard":
            folder, lock = control_folder, control_lock
            manifest = folder / "final_dataset.csv"
        else:
            if not (OUTPUT / name / "test_summary.json").is_file():
                raise ValueError("Train the lightweight model before exporting its selected weights")
            folder, manifest = prepare_lightweight(rows, dataset, control_folder, reference_hash)
            lock = baseline.read_json(folder / "selection_lock.json")
            baseline.checked_test_results(folder, CONDITION, lock)
        item = lock["selected"][str(seed)]
        jobs.append((name, folder / item["evaluation_weights"], manifest))

    env = os.environ.copy()
    env["PATH"] = os.pathsep.join(map(str, (python.parent, python.parent / "Library/bin",
                                          python.parent / "Scripts", env["PATH"])))
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    for name, weight, manifest in jobs:
        out = OUTPUT / "tflite" / name / f"seed_{seed}"
        subprocess.run([str(python), str(baseline.ROOT / "depth_lightweight_export.py"),
                        "--model", name, "--weights", str(weight), "--manifest", str(manifest),
                        "--coco", str(coco), "--output", str(out)], check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--model", nargs="+", action="extend", type=str.lower,
                        choices=(*MODELS, "all"), help="Choose one or more decoders (default: both)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Verify inputs and the control without training")
    mode.add_argument("--export", action="store_true", help="Export selected weights as FP32 and FP16 TFLite")
    parser.add_argument("--seed", type=int, choices=baseline.SEEDS, default=None, help="Export seed (default: 42)")
    args = parser.parse_args()
    requested = set(args.model or ("all",))
    if "all" in requested and len(requested) > 1:
        parser.error("Use --model all on its own or list model names")
    if args.seed is not None and not args.export:
        parser.error("--seed is used with --export")
    requested = tuple(name for name in MODELS if "all" in requested or name in requested)
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    _, reference, reference_hash = baseline.saved_baseline(dataset)
    control = matched_control(CONDITION, rows, dataset, reference_hash, None)
    if args.verify:
        completed = (OUTPUT / "lightweight/test_summary.json").is_file()
        print(json.dumps({
            "dataset_id": dataset["dataset_id"], "models": requested, "condition": CONDITION,
            "depth_loss": "uniform SoftDelta", "training_runs": len(baseline.SEEDS)
            if "lightweight" in requested and not completed else 0,
            "epochs": baseline.EPOCHS, "seeds": baseline.SEEDS, "precision": "FP32",
            "batch_size": baseline.BASE_CFG["batch_size"], "model_sizes": model_sizes(),
            "cuda_available": torch.cuda.is_available(),
        }, indent=2))
        return
    if not args.export and "lightweight" in requested and not torch.cuda.is_available():
        parser.error("CUDA is required for lightweight training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        if args.export:
            export_models(requested, args.seed or baseline.SEEDS[0], rows, coco, dataset, control, reference_hash)
        else:
            compare(requested, rows, coco, dataset, control, reference, reference_hash)


if __name__ == "__main__":
    main()
