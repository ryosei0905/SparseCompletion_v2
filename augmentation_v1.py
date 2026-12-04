"""Compare selectable train augmentation profiles with the matching no-augmentation results."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import torch

import aux_ablation as aux
import final_baseline as baseline
from augmentation import PROFILES


OUTPUT = baseline.ROOT / ".local/augmentation_v1"
CONTROL = "no-augmentation"
CONTROL_REVISION = "54919340f412ca3819c0f4dc288de0391ea6fec1"
MODEL_OPTIONS = aux.VARIANTS["main-only"]


def controls(dataset, lock_hash, conditions=baseline.CONDITIONS):
    results = {}
    test_hashes = {}
    for condition in conditions:
        folder = aux.OUTPUT / "main-only" / condition.replace("/", "_")
        protocol = baseline.read_json(folder / "protocol.json")
        source, order = condition.split("/")
        expected = dict(dataset=dataset, model_options=MODEL_OPTIONS, reference_lock_sha256=lock_hash,
                        seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS, precision="FP32",
                        batch_size=baseline.BASE_CFG["batch_size"], depth_source=source, kpt_order=order,
                        torch_version=str(torch.__version__))
        lock = baseline.read_json(folder / "selection_lock.json")
        if (any(protocol[key] != value for key, value in expected.items())
                or lock["imported_reference_lock_sha256"] != lock_hash):
            raise ValueError(f"The no-augmentation control protocol differs for {condition}")
        if source == "pseudo" and protocol["teacher_coverage_sha256"] != baseline.digest(
                baseline.GRID / "teacher_coverage.json"):
            raise ValueError(f"The no-augmentation teacher coverage differs for {condition}")
        results[condition] = baseline.checked_test_results(folder, condition, lock)
        test_hashes[condition] = baseline.digest(folder / "test_results.csv")
    return results, test_hashes


def run_grid(profiles, conditions, rows, coco, dataset, prepared, control):
    teacher_rows, _, reference, lock_hash, teacher_hash = prepared
    control_results, control_hashes = control
    results = {CONTROL: control_results}
    for profile in PROFILES:
        for condition in baseline.CONDITIONS:
            folder = OUTPUT / profile / condition.replace("/", "_")
            source, order = condition.split("/")
            requested = profile in profiles and condition in conditions
            expected = dict(dataset=dataset, augmentation_profile=profile, augmentation=PROFILES[profile],
                            depth_source=source, kpt_order=order, model_options=MODEL_OPTIONS,
                            reference_lock_sha256=lock_hash, control_commit=CONTROL_REVISION,
                            control_test_sha256=control_hashes[condition])
            if requested:
                csv_path = baseline.prepare_run(
                    folder, teacher_rows if source == "pseudo" else rows,
                    extra_sources=("augmentation.py", "augmentation_v1.py", "aux_ablation.py"),
                    teacher_coverage_sha256=teacher_hash if source == "pseudo" else None, **expected,
                )
                if not (folder / "test_summary.json").is_file():
                    print(f"Training {profile} | {condition}", flush=True)
                    runs = {seed: baseline.train_seed(
                        seed, csv_path, coco, output_root=folder, depth_source=source, kpt_order=order,
                        model_options=MODEL_OPTIONS, augmentation_profile=profile) for seed in baseline.SEEDS}
                    baseline.finalize(runs, csv_path, coco, output_root=folder, reference=reference,
                                      reference_hash=lock_hash, model_options=MODEL_OPTIONS)
                else:
                    print(f"Reusing completed {profile} | {condition}", flush=True)
            if (folder / "test_summary.json").is_file():
                protocol = baseline.read_json(folder / "protocol.json")
                lock = baseline.read_json(folder / "selection_lock.json")
                if (any(protocol[key] != value for key, value in expected.items())
                        or lock["imported_reference_lock_sha256"] != lock_hash):
                    raise ValueError(f"The saved augmentation protocol differs for {profile} | {condition}")
                results.setdefault(profile, {})[condition] = baseline.checked_test_results(folder, condition, lock)
                aux.write_comparison(results, lock_hash, output=OUTPUT, control=CONTROL,
                                     control_revision=CONTROL_REVISION, delta_label="augmentation_minus_control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--profile", nargs="+", action="extend", choices=(*PROFILES, "all"), required=True)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), required=True)
    parser.add_argument("--verify", action="store_true", help="Check existing inputs and control runs without training")
    args = parser.parse_args()
    profiles = tuple(p for p in PROFILES if "all" in args.profile or p in args.profile)
    conditions = tuple(c for c in baseline.CONDITIONS if "all" in args.condition or c in args.condition)
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    prepared = aux.imported_results(rows, dataset, use_pseudo=any(c.startswith("pseudo/") for c in conditions))
    control = controls(dataset, prepared[3])
    if args.verify:
        print(json.dumps(dict(profiles=profiles, conditions=conditions, dataset=dataset,
                              new_runs=len(profiles) * len(conditions) * len(baseline.SEEDS),
                              seeds=baseline.SEEDS, epochs=baseline.EPOCHS, precision="FP32",
                              batch_size=baseline.BASE_CFG["batch_size"], model_options=MODEL_OPTIONS,
                              cuda_available=torch.cuda.is_available()), indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        run_grid(profiles, conditions, rows, coco, dataset, prepared, control)


if __name__ == "__main__":
    main()
