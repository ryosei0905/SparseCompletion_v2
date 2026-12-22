"""Compare narrower four-stage depth decoders with the saved main-only control."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess

from filelock import FileLock
import torch

from aux_ablation import COMPARISON_METRICS, IMPORT_REVISION, teacher_manifest
import final_baseline as baseline


CONTROL_REVISION = "57c016717df9aafce6180e0125f1aec019af6d0b"
CONTROL_RUN = "auxiliary_task_ablation_v1/main-only"
EXPERIMENT = "depth_decoder_width_v1"
CONTROL_OPTIONS = {"predict_bbox": False, "predict_height": False}
PROFILES = {
    "width75": (192, 96, 48, 24),
    "width50": (128, 64, 32, 16),
}
COMPARE_METRICS = (*COMPARISON_METRICS, "5-10m_RMSE", "10-20m_RMSE")


def control_source(name):
    if name == "model.py":
        return subprocess.check_output(["git", "show", f"{CONTROL_REVISION}:{name}"],
                                       cwd=baseline.ROOT)
    return (baseline.ROOT / name).read_bytes()


def check_control(local, rows, dataset, condition, teacher_hash):
    slug = condition.replace("/", "_")
    folder = local / CONTROL_RUN / slug
    source, order = condition.split("/")
    reference_file = local / baseline.RESULTS.name / "selection_lock.json"
    reference_lock = baseline.read_json(reference_file)
    reference = reference_lock["reference_validation_mean"]
    reference_hash = baseline.digest(reference_file)
    manifest_hash = sha256(baseline.csv_data(rows)).hexdigest()
    expected = dict(
        dataset=dataset, effective_csv_sha256=manifest_hash,
        torch_version=str(torch.__version__), seeds=list(baseline.SEEDS),
        epochs=baseline.EPOCHS, batch_size=baseline.BASE_CFG["batch_size"],
        precision="FP32", depth_source=source, kpt_order=order,
        model_options=CONTROL_OPTIONS, import_commit=IMPORT_REVISION,
        reference_lock_sha256=reference_hash,
        teacher_coverage_sha256=teacher_hash,
    )
    protocol = baseline.read_json(folder / "protocol.json")
    if (any(protocol.get(key) != value for key, value in expected.items())
            or baseline.digest(folder / "final_dataset.csv") != manifest_hash):
        raise ValueError(f"Saved main-only protocol differs for {condition}")
    for name, expected_hash in protocol["source_sha256"].items():
        content = control_source(name).replace(b"\r\n", b"\n")
        if expected_hash not in {sha256(content).hexdigest(),
                                 sha256(content.replace(b"\n", b"\r\n")).hexdigest()}:
            raise ValueError(f"Saved main-only source differs for {condition}: {name}")
    selection = folder / "selection_lock.json"
    lock = baseline.read_json(selection)
    if (lock["imported_reference_lock_sha256"] != reference_hash
            or lock["reference_validation_mean"] != reference):
        raise ValueError(f"Validation reference differs for {condition}")
    control = baseline.checked_test_results(folder, condition, lock)
    return control, reference, reference_hash, baseline.digest(selection)


def write_comparison(output, control, candidate, condition, profile, reference_hash, control_hash):
    rows = []
    for before, after in zip(control, candidate, strict=True):
        if before["seed"] != after["seed"]:
            raise ValueError("Control and candidate use different seeds")
        row = dict(seed=int(after["seed"]), control_epoch=int(before["selected_epoch"]),
                   candidate_epoch=int(after["selected_epoch"]))
        for metric in COMPARE_METRICS:
            prior, current = float(before[metric]), float(after[metric])
            row.update({f"control_{metric}": prior, f"candidate_{metric}": current,
                        f"delta_{metric}": current - prior})
        rows.append(row)
    summary = {}
    for metric in COMPARE_METRICS:
        differences = [row[f"delta_{metric}"] for row in rows]
        summary[metric] = dict(
            control=mean(row[f"control_{metric}"] for row in rows),
            candidate=mean(row[f"candidate_{metric}"] for row in rows),
            paired_delta_mean=mean(differences), paired_delta_sd=stdev(differences),
        )
    temporary = output / "comparison.csv.tmp"
    temporary.write_bytes(baseline.csv_data(rows))
    temporary.replace(output / "comparison.csv")
    baseline.write_json(output / "comparison.json", dict(
        condition=condition, profile=profile, control=CONTROL_RUN,
        decoder_ch=PROFILES[profile], delta="candidate_minus_control",
        dataset_id=baseline.DATASET_ID,
        test_images=baseline.SPLIT_SIZES["test"], reference_lock_sha256=reference_hash,
        control_selection_sha256=control_hash, metrics=summary,
    ))


def run_condition(local, rows, coco, dataset, condition, teacher_hash, profile, *, verify):
    control, reference, reference_hash, control_hash = check_control(
        local, rows, dataset, condition, teacher_hash)
    slug = condition.replace("/", "_")
    output = local / EXPERIMENT / profile / slug
    candidate_options = {**CONTROL_OPTIONS, "decoder_ch": list(PROFILES[profile])}
    completed = (output / "test_summary.json").is_file()
    print(json.dumps(dict(
        profile=profile, condition=condition, control=f"{CONTROL_RUN}/{slug}",
        model_options=candidate_options, seeds=list(baseline.SEEDS),
        epochs=baseline.EPOCHS, batch_size=baseline.BASE_CFG["batch_size"],
        precision="FP32", candidate_completed=completed,
        new_seed_runs_upper_bound=0 if completed else len(baseline.SEEDS),
        cuda_available=torch.cuda.is_available(), output=str(output),
    ), ensure_ascii=False), flush=True)
    if verify:
        return
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "run.lock"), timeout=0):
        source, order = condition.split("/")
        csv_path = baseline.prepare_run(
            output, rows, dataset, extra_sources=("aux_ablation.py", "depth_decoder_width.py"),
            depth_source=source, kpt_order=order, model_options=candidate_options,
            import_commit=IMPORT_REVISION, reference_lock_sha256=reference_hash,
            control_selection_sha256=control_hash, teacher_coverage_sha256=teacher_hash,
        )
        if not (output / "test_summary.json").is_file():
            runs = {seed: baseline.train_seed(
                seed, csv_path, coco, output_root=output, depth_source=source,
                kpt_order=order, model_options=candidate_options,
            ) for seed in baseline.SEEDS}
            baseline.finalize(runs, csv_path, coco, output_root=output,
                              reference=reference, reference_hash=reference_hash,
                              model_options=candidate_options)
        lock = baseline.read_json(output / "selection_lock.json")
        if lock["imported_reference_lock_sha256"] != reference_hash:
            raise ValueError(f"Candidate selected with a different reference: {condition}")
        candidate = baseline.checked_test_results(output, condition, lock)
        write_comparison(output, control, candidate, condition, profile,
                         reference_hash, control_hash)
        print(f"Paired results: {output / 'comparison.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=baseline.ROOT,
                        help=argparse.SUPPRESS)
    parser.add_argument("--data-root", type=Path, help="Shared final dataset directory")
    parser.add_argument("--profile", nargs="+", action="extend", type=str.lower,
                        choices=(*PROFILES, "all"),
                        help="Decoder widths to compare; omitted means both profiles")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"),
                        help="One or more conditions; omitted means all four")
    parser.add_argument("--verify", action="store_true",
                        help="Check dataset, selected control weights and protocol without training")
    args = parser.parse_args()
    requested_profiles = args.profile or ["all"]
    requested = args.condition or ["all"]
    if "all" in requested_profiles and requested_profiles != ["all"]:
        parser.error("Use --profile all alone or list individual profiles")
    if "all" in requested and requested != ["all"]:
        parser.error("Use --condition all alone or list individual conditions")
    profiles = [p for p in PROFILES if "all" in requested_profiles or p in requested_profiles]
    conditions = [c for c in baseline.CONDITIONS if "all" in requested or c in requested]
    if not args.verify and not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    workspace = args.workspace.resolve(strict=True)
    local = workspace / ".local"
    baseline.RESULTS = local / baseline.RESULTS.name
    baseline.GRID = local / baseline.GRID.name
    data = args.data_root or workspace / "data"
    if args.data_root is None and not data.is_dir():
        data = workspace.parent / "SparseCompletion_data"
    rows, coco, dataset = baseline.final_inputs(data.resolve(strict=True))
    teachers = (teacher_manifest(rows) if any(c.startswith("pseudo/") for c in conditions)
                else None)
    for profile in profiles:
        for condition in conditions:
            run_rows, teacher_hash = teachers if condition.startswith("pseudo/") else (rows, None)
            run_condition(local, run_rows, coco, dataset, condition, teacher_hash,
                          profile, verify=args.verify)


if __name__ == "__main__":
    main()
