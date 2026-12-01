"""Complete the imported four-condition comparison on the fixed final split."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import numpy as np
import torch

import final_baseline as baseline


ROOT = baseline.ROOT
GRID = ROOT / ".local/final_import_grid_100_fp32"
REMAINING = (("gt", "canonical"), ("pseudo", "raw"), ("pseudo", "canonical"))


def saved_baseline(dataset):
    root = baseline.RESULTS
    protocol = baseline.read_json(root / "protocol.json")
    expected = dict(dataset=dataset, seeds=list(baseline.SEEDS), epochs=baseline.EPOCHS,
                    precision="FP32", batch_size=32, depth_source="gt", kpt_order="raw")
    if any(protocol[key] != value for key, value in expected.items()):
        raise ValueError("Saved GT/raw data or training protocol differs from this comparison")
    lock_path = root / "selection_lock.json"
    lock = baseline.read_json(lock_path)
    reference = lock["reference_validation_mean"]
    registered = set(lock["selected"])
    if registered != set(map(str, baseline.SEEDS)) or lock["reference_epoch"] != baseline.EPOCHS:
        raise ValueError("Saved GT/raw is missing some reference runs")
    if set(reference) != set(baseline.METRICS) or not all(isfinite(v) and v > 0 for v in reference.values()):
        raise ValueError("Saved GT/raw does not contain a valid validation reference")
    rows = baseline.read_rows(root / "test_results.csv")
    if [int(row["seed"]) for row in rows] != list(baseline.SEEDS):
        raise ValueError("Saved GT/raw must have one test row per seed")
    for row in rows:
        seed = row["seed"]
        entry = lock["selected"][seed]
        validation = baseline.read_json(root / f"seed_{seed}/validation.json")
        if (validation[-1]["epoch"] != baseline.EPOCHS or row["split"] != "test"
                or int(row["n_samples"]) != baseline.SPLIT_SIZES["test"]
                or int(row["selected_epoch"]) != entry["epoch"]
                or row["depth_source"] != "gt" or row["kpt_order"] != "raw"
                or baseline.digest(root / entry["evaluation_weights"]) != entry["sha256"]):
            raise ValueError(f"Saved GT/raw test or selected weights differ for seed {seed}")
    return rows, reference, baseline.digest(lock_path)


def teacher_snapshot():
    from huggingface_hub import snapshot_download
    from make_teacher_v3 import MODEL_ID

    snapshot = Path(snapshot_download(MODEL_ID, local_files_only=True))
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (snapshot / name).is_file():
            raise FileNotFoundError(snapshot / name)
    return snapshot


def prepare_teachers(rows, snapshot):
    from make_teacher_v3 import main as generate

    teacher_dir = GRID / "teachers"
    training = [row for row in rows if row["split"] == "train"]
    manifest = GRID / "teacher_train.csv"
    manifest.write_bytes(baseline.csv_data(training))
    skipped = set(generate(csv_path=manifest, split="train", snapshot=str(snapshot)))
    missing = {row["frame_id"] for row in training if not Path(row["teacher_path"]).is_file()}
    if missing != skipped or len(missing) == len(training):
        raise RuntimeError("Teacher generation did not produce the expected train-only labels")
    hashes = {}
    for row in training:
        if row["frame_id"] in missing:
            continue
        output = np.load(row["teacher_path"], mmap_mode="r", allow_pickle=False)
        if output.shape != (512, 256) or output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError(f"Invalid teacher tensor: {row['frame_id']}")
        hashes[row["frame_id"]] = baseline.digest(row["teacher_path"])
    baseline.write_json(GRID / "teacher_coverage.json",
                        {"snapshot": snapshot.name, "train_frames": len(training),
                         "teacher_frames": len(training) - len(missing),
                         "skipped_insufficient_sensor_depth": sorted(missing), "labels_sha256": hashes,
                         "calibration_sha256": baseline.digest(teacher_dir / "_calib_log.json")})


def verify_teachers(rows, snapshot):
    coverage = baseline.read_json(GRID / "teacher_coverage.json")
    if coverage["snapshot"] != snapshot.name:
        raise ValueError("The cached teachers use a different model revision")
    hashes = coverage["labels_sha256"]
    skipped = set(coverage["skipped_insufficient_sensor_depth"])
    for row in rows:
        if row["split"] != "train":
            continue
        frame, path = row["frame_id"], Path(row["teacher_path"])
        if frame in skipped:
            if path.exists():
                raise ValueError(f"An unexpected teacher label was added: {frame}")
        elif not path.is_file() or baseline.digest(path) != hashes.get(frame):
            raise ValueError(f"Teacher label is missing or changed: {frame}")


def report_comparison(results):
    rows = []
    summary = {}
    for condition, group in results.items():
        sample = []
        for result in group:
            sample.append({"condition": condition, **result})
        rows.extend(sample)
        primary = (*baseline.METRICS, "RMSE", "0-5m_RMSE", "point_angle_nonshort_mae_deg", "light_acc")
        keys = [k for k in group[0] if k in primary or k.endswith(("_precision", "_recall", "_f1"))]
        summary[condition] = {
            "selected_epochs": {str(r["seed"]): int(r["selected_epoch"]) for r in group},
            "mean": {k: mean(float(r[k]) for r in group) for k in keys},
            "seed_sd": {k: stdev(float(r[k]) for r in group) for k in keys},
        }
    (GRID / "comparison_test_results.csv").write_bytes(baseline.csv_data(rows))
    baseline.write_json(GRID / "comparison_test_summary.json",
                        {"dataset_id": baseline.DATASET_ID, "test_images": baseline.SPLIT_SIZES["test"],
                         "seeds": list(baseline.SEEDS), "conditions": summary})
    print(f"Four-condition comparison: {GRID / 'comparison_test_summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "data" if (ROOT / "data").is_dir() else ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--verify", action="store_true", help="Check inputs without training or generating teachers")
    args = parser.parse_args()
    rows, coco, dataset = baseline.final_inputs(args.data_root.resolve())
    previous, reference, reference_hash = saved_baseline(dataset)
    snapshot = teacher_snapshot()
    if args.verify:
        print(json.dumps({"dataset": dataset, "remaining": ["/".join(pair) for pair in REMAINING],
                          "baseline_reference_ready": True, "epochs": baseline.EPOCHS,
                          "seeds": baseline.SEEDS, "teacher_snapshot": snapshot.name}, indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this comparison")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    GRID.mkdir(parents=True, exist_ok=True)
    with FileLock(str(GRID / "run.lock"), timeout=0):
        for row in rows:
            row["teacher_path"] = (str(GRID / "teachers" / (row["frame_id"] + ".npy"))
                                   if row["split"] == "train" else "")
        inputs = baseline.csv_data(rows)
        protocol = dict(dataset=dataset, effective_csv_sha256=baseline.sha256(inputs).hexdigest(),
                        teacher_snapshot=snapshot.name, teacher_script_sha256=baseline.digest(ROOT / "make_teacher_v3.py"),
                        reference_lock_sha256=reference_hash, epochs=baseline.EPOCHS, seeds=list(baseline.SEEDS),
                        precision="FP32", batch_size=32,
                        source_sha256={name: baseline.digest(ROOT / name)
                                       for name in (*baseline.MODEL_FILES, "final_grid.py")})
        lock = GRID / "protocol.json"
        csv_path = GRID / "final_dataset.csv"
        if lock.exists():
            if baseline.read_json(lock) != protocol or baseline.digest(csv_path) != protocol["effective_csv_sha256"]:
                raise ValueError("Grid input or implementation changed since this run started")
        else:
            csv_path.write_bytes(inputs)
            baseline.write_json(lock, protocol)

        results = {"gt/raw": previous}
        teachers_ready = False
        for source, order in REMAINING:
            folder = GRID / f"{source}_{order}"
            folder.mkdir(exist_ok=True)
            if source == "pseudo" and not teachers_ready:
                if (GRID / "teacher_coverage.json").is_file():
                    verify_teachers(rows, snapshot)
                else:
                    prepare_teachers(rows, snapshot)
                teachers_ready = True
            print(f"Training condition: {source}/{order}", flush=True)
            trained = {seed: baseline.train_seed(seed, csv_path, coco, output_root=folder,
                                                depth_source=source, kpt_order=order)
                       for seed in baseline.SEEDS}
            results[f"{source}/{order}"] = baseline.finalize(trained, csv_path, coco, output_root=folder,
                                                            reference=reference, reference_hash=reference_hash)
        report_comparison(results)


if __name__ == "__main__":
    main()
