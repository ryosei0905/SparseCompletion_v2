"""Convert the encoder study and compare the exported models on the fixed final test."""

import argparse
import hashlib
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

from encoder_comparison import CONDITION, CONTROL_ENCODER, ENCODERS, EXPERIMENT, MODEL_OPTIONS, choose_encoders
import export_branch_tflite as exporter
import final_baseline as baseline


BRANCH = "2026-12-10-encoder-comparison-v1"
CONTROL_BRANCH = "2026-12-01-auxiliary-task-ablation-v1"


def smoke_jobs(output, samples, encoders):
    """Create temporary, pretrained-backbone models to verify the complete conversion path."""
    import torch
    from model import MultiTaskNet

    model_source = baseline.ROOT / "model.py"
    model_hash = exporter.digest(model_source)
    converter_hash = ":".join(exporter.digest(baseline.ROOT / name)
                              for name in ("export_branch_tflite.py", "tflite_conversion.py"))
    image_hashes = {p.name: exporter.digest(p) for p in samples}
    for encoder in encoders:
        torch.manual_seed(baseline.SEEDS[0])
        options = {**MODEL_OPTIONS, "encoder_name": encoder}
        model = MultiTaskNet(pretrained=True, **options)
        checkpoint = output / (encoder + ".pt")
        torch.save(model.state_dict(), checkpoint)
        yield exporter.Job(BRANCH, encoder, CONDITION, baseline.SEEDS[0], 0, checkpoint,
                           exporter.digest(checkpoint), model_hash, model_source,
                           output / encoder, options, samples, image_hashes, converter_hash)


def selected_jobs(local, output, samples, encoders):
    args = (local, output, (CONDITION,), baseline.SEEDS)
    jobs = exporter.collect_jobs((CONTROL_BRANCH,), *args, "main-only", samples)
    targets = set(encoders) - {CONTROL_ENCODER}
    expected = {(f"{EXPERIMENT}/gt_raw/{encoder}", seed)
                for encoder in targets for seed in baseline.SEEDS}
    if targets:
        # Collect only requested profiles so an in-progress experiment cannot block a finished one.
        for encoder in encoders:
            if encoder in targets:
                folder = local / EXPERIMENT / "gt_raw" / encoder
                if not (folder / "test_summary.json").is_file():
                    raise ValueError(f"Finish training {encoder} before TFLite comparison: {folder}")
                jobs += exporter.collect_jobs((BRANCH,), *args, encoder, samples)
    expected |= {("auxiliary_task_ablation_v1/main-only/gt_raw", seed) for seed in baseline.SEEDS}
    scheduled = {(job.run, job.seed) for job in jobs}
    if len(jobs) != len(expected) or scheduled != expected:
        missing = ", ".join(f"{run} (seed {seed})" for run, seed in sorted(expected - scheduled))
        raise ValueError(f"Finish training the selected encoders before TFLite comparison. Missing: {missing}")
    for job in jobs:
        name = job.run.split("/")[-1]
        recorded = job.options.get("encoder_name", CONTROL_ENCODER)
        if recorded != (CONTROL_ENCODER if job.branch == CONTROL_BRANCH else name):
            raise ValueError(f"Checkpoint protocol names a different encoder: {job.run}")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--encoder", nargs="+", choices=ENCODERS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    local = args.local.resolve()
    experiment = local / EXPERIMENT / "gt_raw"
    manifest = local / baseline.RESULTS.name / "final_dataset.csv"
    rows, _, dataset = baseline.final_inputs(args.data_root.resolve())
    _, _, reference_hash = baseline.saved_baseline(dataset, root=manifest.parent)
    # Verify the exact validation sample paths before conversion.
    recorded = baseline.read_json(manifest.with_name("protocol.json"))
    if hashlib.sha256(baseline.csv_data(rows)).hexdigest() != recorded["effective_csv_sha256"]:
        raise ValueError("The current data paths differ from the saved final inputs")
    samples = exporter.sample_paths(manifest)
    encoders = choose_encoders(args.encoder)
    if args.smoke:
        with TemporaryDirectory(prefix="sparsecompletion-encoder-") as directory:
            output = Path(directory)
            jobs = list(smoke_jobs(output, samples, encoders))
            exporter.export_jobs(output, jobs, workers=min(args.workers, 2))
        return
    experiment.mkdir(parents=True, exist_ok=True)
    output = experiment / "tflite"
    with FileLock(str(experiment / "tflite.lock"), timeout=0):
        jobs = selected_jobs(local, output, samples, encoders)
        for job in jobs:
            lock = baseline.read_json(local / job.run / "selection_lock.json")
            if lock.get("imported_reference_lock_sha256") != reference_hash:
                raise ValueError(f"Different validation reference: {job.run}, seed {job.seed}")
        exporter.export_jobs(output, jobs, workers=min(args.workers, 2))
        if not args.export_only:
            subprocess.run([
                sys.executable, "-u", str(baseline.ROOT / "evaluate_branch_tflite.py"),
                "--local", str(local), "--data-root", str(args.data_root.resolve()),
                "--exports", str(output), "--output", str(experiment / "tflite_test"),
                "--workers", str(args.workers),
            ], check=True, cwd=baseline.ROOT)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
