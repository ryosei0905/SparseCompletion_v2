"""Compare a narrower lightweight decoder with matched archived controls."""

import argparse
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch

from aux_ablation import teacher_manifest
import depth_lightweight as light
import depth_near_range as near
import final_baseline as baseline
from model import MultiTaskNet


EXPERIMENT = "depth_lightweight_selective_width_v1"
LIGHT_REVISION = "3814e5d"
WIDTHS = (256, 128, 48, 24)
OPTIONS = {**light.MODELS["lightweight"], "decoder_ch": list(WIDTHS)}


def _archived_source(name):
    return subprocess.check_output(["git", "show", f"{LIGHT_REVISION}:{name}"], cwd=baseline.ROOT)


def archived_lightweight(local, condition, rows, dataset, reference_hash, teacher_hash,
                         control_folder):
    """Reuse the completed lightweight run only if its protocol and files match."""
    folder = local / "depth_lightweight_v1" / condition.replace("/", "_") / "lightweight"
    if not folder.exists():
        return None
    protocol = baseline.read_json(folder / "protocol.json")
    source, order = condition.split("/")
    expected = dict(dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                    precision="FP32", batch_size=baseline.BASE_CFG["batch_size"],
                    effective_csv_sha256=sha256(baseline.csv_data(rows)).hexdigest(),
                    torch_version=str(torch.__version__), depth_source=source, kpt_order=order,
                    model_options=light.MODELS["lightweight"],
                    reference_lock_sha256=reference_hash,
                    teacher_coverage_sha256=teacher_hash,
                    control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
                    control_test_sha256=baseline.digest(control_folder / "test_results.csv"))
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Archived lightweight run differs from {condition} control")
    for name, expected_hash in protocol["source_sha256"].items():
        content = _archived_source(name).replace(b"\r\n", b"\n")
        if expected_hash not in {sha256(content).hexdigest(),
                                 sha256(content.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"Archived lightweight source differs: {name}")
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock["imported_reference_lock_sha256"] != reference_hash:
        raise ValueError("Archived lightweight validation reference differs")
    return folder, baseline.checked_test_results(folder, condition, lock), lock


def model_sizes():
    return {name: sum(p.numel() for p in MultiTaskNet(pretrained=False, **options).parameters())
            for name, options in (("main-only", near.MODEL_OPTIONS),
                                  ("lightweight", light.MODELS["lightweight"]),
                                  ("selective-width", OPTIONS))}


def unsafe_green_count(row):
    """No-Light or Red predicted Green; class order is No-Light, Green, Red."""
    cm = ast.literal_eval(row["light_cm"]) if isinstance(row["light_cm"], str) else row["light_cm"]
    if len(cm) != 3 or any(len(line) != 3 for line in cm):
        raise ValueError("Expected a 3x3 signal confusion matrix")
    return int(cm[0][1] + cm[2][1])


def write_safety_counts(output, groups):
    by_seed = {}
    for name, rows in groups.items():
        by_seed[name] = {str(row["seed"]): unsafe_green_count(row) for row in rows}
    baseline.write_json(output / "false_green_counts.json", by_seed)


def compare(condition, rows, coco, dataset, controls, reference, reference_hash,
            teacher_hash, local):
    source, order = condition.split("/")
    control_folder, original, control_lock = controls
    prior_light = archived_lightweight(local, condition, rows, dataset,
                                       reference_hash, teacher_hash, control_folder)
    output = local / EXPERIMENT / condition.replace("/", "_")
    folder = output / "selective-width"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        csv_path = baseline.prepare_run(
            folder, rows, dataset,
            extra_sources=("aux_ablation.py", "depth_near_range.py", "entrance_depth.py",
                           "depth_lightweight.py", "depth_lightweight_selective_width.py"),
            depth_source=source, kpt_order=order, model_options=OPTIONS,
            reference_lock_sha256=reference_hash, teacher_coverage_sha256=teacher_hash,
            control_selection_sha256=baseline.digest(control_folder / "selection_lock.json"),
            control_test_sha256=baseline.digest(control_folder / "test_results.csv"))
        if not (folder / "test_summary.json").is_file():
            runs = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                             depth_source=source, kpt_order=order,
                                             model_options=OPTIONS) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=folder,
                              reference=reference, reference_hash=reference_hash,
                              model_options=OPTIONS, entrance_breakdown=True)
        lock = baseline.read_json(folder / "selection_lock.json")
        candidate = baseline.checked_test_results(folder, condition, lock)
        standard = light.saved_standard_rows(condition, control_folder, original)
        near.write_comparison(output, condition, standard, candidate, reference_hash,
                              profile="selective-width", control_profile="main-only")
        if prior_light is not None:
            _, light_rows, _ = prior_light
            incremental = output / "against-lightweight"
            incremental.mkdir(exist_ok=True)
            near.write_comparison(incremental, condition, light_rows, candidate, reference_hash,
                                  profile="selective-width", control_profile="lightweight")
        groups = {"main-only": original, "selective-width": candidate}
        if prior_light is not None:
            groups["lightweight"] = prior_light[1]
        write_safety_counts(output, groups)
        baseline.write_json(output / "model_sizes.json", model_sizes())
        print(f"Comparisons saved: {output}", flush=True)


def export(conditions, seed, inputs, coco, dataset, controls, reference_hash, local):
    default = Path.home() / "anaconda3/envs/sparsecompletion-v5-convert/python.exe"
    python = Path(os.environ.get("SPARSECOMPLETION_CONVERTER", default)).resolve()
    if not python.is_file():
        raise FileNotFoundError(f"Conversion Python missing: {python}")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join((str(python.parent), str(python.parent / "Library/bin"),
                                   str(python.parent / "Scripts"), env["PATH"]))
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    for condition in conditions:
        rows, teacher_hash = inputs[condition.split("/")[0]]
        folder = local / EXPERIMENT / condition.replace("/", "_") / "selective-width"
        if not (folder / "test_summary.json").is_file():
            raise ValueError(f"Train and evaluate selective-width {condition} before exporting")
        lock = baseline.read_json(folder / "selection_lock.json")
        baseline.checked_test_results(folder, condition, lock)
        selected = lock["selected"][str(seed)]
        out = folder.parent / "tflite" / f"seed_{seed}"
        subprocess.run([str(python), str(baseline.ROOT / "depth_lightweight_export.py"),
                        "--condition", condition, "--weights", str(folder / selected["evaluation_weights"]),
                        "--manifest", str(folder / "final_dataset.csv"),
                        "--coco", str(coco),
                        "--output", str(out), "--decoder-ch", *map(str, WIDTHS)],
                       check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"),
                        help="One or more conditions; omitted means all four")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check inputs and controls only")
    mode.add_argument("--export", action="store_true", help="Export selected TFLite weights")
    parser.add_argument("--seed", type=int, choices=baseline.SEEDS)
    args = parser.parse_args()
    requested = args.condition or ["all"]
    if "all" in requested and requested != ["all"]:
        parser.error("Use --condition all alone or list individual conditions")
    if args.seed is not None and not args.export:
        parser.error("--seed is used with --export")
    conditions = tuple(c for c in baseline.CONDITIONS if "all" in requested or c in requested)
    workspace = args.workspace.resolve(strict=True)
    local = workspace / ".local"
    baseline.RESULTS = local / baseline.RESULTS.name
    baseline.GRID = local / baseline.GRID.name
    near.AUX_OUTPUT = local / "auxiliary_task_ablation_v1"
    light.NEAR_RESULTS = local / "depth_near_range_v1"
    data = args.data_root or workspace / "data"
    if args.data_root is None and not data.is_dir():
        data = workspace.parent / "SparseCompletion_data"
    rows, coco, dataset = baseline.final_inputs(data.resolve(strict=True))
    _, reference, reference_hash = baseline.saved_baseline(dataset)
    inputs = {"gt": (rows, None)}
    if any(c.startswith("pseudo/") for c in conditions):
        inputs["pseudo"] = teacher_manifest(rows)
    controls = {}
    lightweight_available = {}
    for condition in conditions:
        run_rows, teacher_hash = inputs[condition.split("/")[0]]
        controls[condition] = near.matched_control(condition, run_rows, dataset,
                                                   reference_hash, teacher_hash)
        lightweight_available[condition] = archived_lightweight(
            local, condition, run_rows, dataset, reference_hash,
            teacher_hash, controls[condition][0]) is not None
    if args.verify:
        print(json.dumps(dict(dataset_id=dataset["dataset_id"], conditions=conditions,
                              decoder_ch=WIDTHS, model_sizes=model_sizes(),
                              archived_lightweight=lightweight_available,
                              epochs=baseline.EPOCHS, seeds=baseline.SEEDS,
                              batch_size=baseline.BASE_CFG["batch_size"], precision="FP32",
                              cuda_available=torch.cuda.is_available(), output=str(local / EXPERIMENT)),
                         indent=2), flush=True)
        return
    if not args.export and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.export:
        export(conditions, args.seed or baseline.SEEDS[0], inputs, coco, dataset, controls,
               reference_hash, local)
    else:
        for condition in conditions:
            run_rows, teacher_hash = inputs[condition.split("/")[0]]
            compare(condition, run_rows, coco, dataset, controls[condition], reference,
                    reference_hash, teacher_hash, local)


if __name__ == "__main__":
    main()
