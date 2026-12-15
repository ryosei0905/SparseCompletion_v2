"""Compare fixed ImVisible batches with separate and shared encoder statistics."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
from torch.nn import functional as F

import aux_ablation as aux
import final_baseline as baseline
import signal_imvisible as signal


SIGNAL_V2_REVISION = "24b138a342b0cd87655ca1b2eda411da1436bf05"
SEPARATE = "separate-frozen-bn"
MIXED = "mixed-batch"
SOURCES = ("signal_imvisible_mixing.py", "signal_imvisible.py", "augmentation.py",
           "augmentation_v1.py", "aux_ablation.py")


class MixedSignalTraining(signal.ExternalSignalTraining):
    mixed = True

    def forward_mixed(self, model, own_images, external):
        images, labels = (tensor.to(own_images.device, non_blocking=True) for tensor in external)
        outputs = model(own_images, external_images=images)
        light_loss = F.cross_entropy(outputs.pop("external_light"), labels)
        return outputs, signal.EXTERNAL_WEIGHT * light_loss


def archived_separate(folder, condition, expected):
    if not (folder / "test_summary.json").is_file():
        return None
    protocol = baseline.read_json(folder / "protocol.json")
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Saved separate pass uses different inputs: {condition}")
    if baseline.digest(folder / "final_dataset.csv") != expected["effective_csv_sha256"]:
        raise ValueError(f"Saved separate pass manifest differs: {condition}")
    for name, digest in protocol["source_sha256"].items():
        recorded = subprocess.check_output(
            ["git", "show", f"{SIGNAL_V2_REVISION}:{name}"], cwd=baseline.ROOT,
        ).replace(b"\r\n", b"\n")
        if digest not in {sha256(recorded).hexdigest(), sha256(recorded.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"Saved separate pass source differs: {condition}: {name}")
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock["imported_reference_lock_sha256"] != expected["reference_lock_sha256"]:
        raise ValueError(f"Saved separate pass used a different selection reference: {condition}")
    return baseline.checked_test_results(folder, condition, lock)


def train_arm(folder, arm, condition, rows, coco, dataset, train_images, reference, settings):
    csv_path = baseline.prepare_run(folder, rows, dataset, extra_sources=SOURCES,
                                    mixing_mode=arm, **settings)
    if not (folder / "test_summary.json").is_file():
        steps = baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]
        training = MixedSignalTraining if arm == MIXED else signal.ExternalSignalTraining
        runs = {}
        for seed in baseline.SEEDS:
            runs[seed] = baseline.train_seed(
                seed, csv_path, coco, output_root=folder, depth_source=settings["depth_source"],
                kpt_order=settings["kpt_order"], model_options=signal.MODEL_OPTIONS,
                external_signal=training(train_images, steps, seed),
            )
        baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                          reference_hash=settings["reference_lock_sha256"],
                          model_options=signal.MODEL_OPTIONS)
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock["imported_reference_lock_sha256"] != settings["reference_lock_sha256"]:
        raise ValueError(f"Different checkpoint selection reference for {condition}: {arm}")
    return baseline.checked_test_results(folder, condition, lock)


def run_condition(condition, local, rows, coco, dataset, train_images, test_images, identity,
                  reference, reference_hash, teacher_hash, control, control_hash, *, verify):
    slug = condition.replace("/", "_")
    source, order = condition.split("/")
    control_folder = aux.OUTPUT / "main-only" / slug
    inputs_hash = sha256(baseline.csv_data(rows)).hexdigest()
    if baseline.digest(control_folder / "final_dataset.csv") != inputs_hash:
        raise ValueError(f"The main-only control training manifest differs: {condition}")
    settings = dict(depth_source=source, kpt_order=order, model_options=signal.MODEL_OPTIONS,
                    augmentation_profile=None, teacher_coverage_sha256=teacher_hash,
                    control_commit=signal.CONTROL_REVISION, control_test_sha256=control_hash,
                    external_weight=signal.EXTERNAL_WEIGHT, reference_lock_sha256=reference_hash,
                    external=identity, external_per_class=signal.EXTERNAL_PER_CLASS)
    saved = local / "signal_imvisible_v2" / slug
    separate = archived_separate(
        saved, condition, dict(**settings, dataset=dataset, effective_csv_sha256=inputs_hash,
                               seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS, precision="FP32",
                               batch_size=baseline.BASE_CFG["batch_size"], torch_version=str(torch.__version__)),
    )
    output = local / "signal_imvisible_mixing_v1" / slug
    mixed_folder = output / MIXED
    separate_folder = saved if separate is not None else output / SEPARATE
    print(json.dumps({"condition": condition, "seed": baseline.SEEDS, "epochs": baseline.EPOCHS,
                      "reference": "auxiliary_task_ablation_v1/main-only",
                      "reuse_signal_v2_separate": separate is not None,
                      "paired_profiles": [SEPARATE, MIXED], "precision": "FP32",
                      "own_batch": baseline.BASE_CFG["batch_size"],
                      "external_per_class": signal.EXTERNAL_PER_CLASS, "output": str(output)}), flush=True)
    if verify:
        return
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        if separate is None:
            separate = train_arm(separate_folder, SEPARATE, condition, rows, coco, dataset,
                                 train_images, reference, settings)
        mixed = train_arm(mixed_folder, MIXED, condition, rows, coco, dataset,
                          train_images, reference, settings)
        groups = {signal.CONTROL: control, SEPARATE: separate, MIXED: mixed}
        aux.write_comparison(
            {name: {condition: results} for name, results in groups.items()},
            reference_hash, output=output, control=signal.CONTROL,
            control_revision=signal.CONTROL_REVISION, delta_label="signal_minus_main_only",
        )
        paired = output / "vs_separate"
        paired.mkdir(exist_ok=True)
        aux.write_comparison(
            {SEPARATE: {condition: separate}, MIXED: {condition: mixed}},
            reference_hash, output=paired, control=SEPARATE, control_revision=SIGNAL_V2_REVISION,
            delta_label="mixed_minus_separate",
        )
        outside = signal.external_tests(
            test_images, condition, output,
            folders={signal.CONTROL: control_folder, SEPARATE: separate_folder, MIXED: mixed_folder},
        )
        baseline.write_json(output / "signal_comparison.json", {
            "final": signal.signal_report(groups), "imvisible": signal.signal_report(outside),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--profile", choices=(signal.TREATMENT, "all"), default="all",
                        help="Select the V2 three-class profile for the paired mixing comparison")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Train selected conditions (default: all)")
    parser.add_argument("--verify", action="store_true", help="Validate shared inputs without training")
    args = parser.parse_args()
    requested = set(args.condition or ("all",))
    if "all" in requested and len(requested) != 1:
        parser.error("Use --condition all on its own or list individual conditions")
    conditions = tuple(c for c in baseline.CONDITIONS if "all" in requested or c in requested)
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workspace = args.workspace.resolve()
    local = workspace / ".local"
    baseline.RESULTS = local / baseline.RESULTS.name
    baseline.GRID = local / baseline.GRID.name
    aux.OUTPUT = local / aux.OUTPUT.name
    data_root = args.data_root or workspace / "data"
    if args.data_root is None and not data_root.is_dir():
        data_root = workspace.parent / "SparseCompletion_data"
    data_root = data_root.resolve()
    rows, coco, dataset = baseline.final_inputs(data_root)
    teacher_rows, _, reference, reference_hash, teacher_hash = aux.imported_results(
        rows, dataset, use_pseudo=any(c.startswith("pseudo/") for c in conditions),
    )
    control, control_hashes = signal.controls(dataset, reference_hash, conditions)
    train_images, test_images, identity = signal.external_inputs(data_root, rows)
    for condition in conditions:
        pseudo = condition.startswith("pseudo/")
        run_condition(condition, local, teacher_rows if pseudo else rows, coco, dataset,
                      train_images, test_images, identity, reference, reference_hash,
                      teacher_hash if pseudo else None, control[condition], control_hashes[condition],
                      verify=args.verify)


if __name__ == "__main__":
    main()
