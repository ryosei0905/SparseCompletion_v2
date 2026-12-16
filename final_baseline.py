"""Train and compare the four imported V3 conditions on the shared final split."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import numpy as np
from local_runtime import ROOT
from train_v3 import BASE_CFG, run_name, train
from evaluate_v3 import evaluate_ckpt
import torch


SEEDS = (42, 43, 44)
EPOCHS = 100
DATASET_ID = "capture_annotation_2026-12-01_final"
METRICS = ("point_angle_mae_deg", "2-5m_RMSE", "light_macro_f1")
SPLIT_SIZES = {"train": 3727, "val": 528, "test": 1074}
RESULTS = ROOT / ".local/final_baseline_gt_raw_100_fp32"
GRID = ROOT / ".local/final_import_grid_100_fp32"
CONDITIONS = ("gt/raw", "gt/canonical", "pseudo/raw", "pseudo/canonical")
MODEL_FILES = ("final_baseline.py", "train_v3.py", "evaluate_v3.py", "evaluate.py", "dataset.py",
               "model.py", "train.py", "loss.py", "box_ops.py", "kpt_order.py", "local_runtime.py",
               "train_teacher_only.py")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def save(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_data(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def final_inputs(data_root):
    """Read the fixed split from the existing workspace without copying image/depth data."""
    source = data_root / "annotations/final/dataset.csv"
    coco = (data_root / "final/valid/_annotations.coco.json").resolve(strict=True)
    report = read_json(source.with_name("preparation.json"))
    hashes = {"csv_sha256": digest(source), "coco_sha256": digest(coco)}
    if report["dataset_id"] != DATASET_ID or any(report[k] != v for k, v in hashes.items()):
        raise ValueError("The final split or annotation differs from its preparation record")
    rows = read_rows(source)
    split_sizes = dict(Counter(row["split"] for row in rows))
    if split_sizes != SPLIT_SIZES or len({row["frame_id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected final split sizes or repeated frame IDs: {split_sizes}")
    catalog = {x["file_name"]: x for x in read_json(coco)["images"]}
    assignments = {"session": {}, "pixel_sha256": {}}
    for row in rows:
        for key, assigned in assignments.items():
            if assigned.setdefault(row[key], row["split"]) != row["split"]:
                raise ValueError(f"Cross-split {key}: {row[key]}")
        for key in ("img_path", "depth_path"):
            path = (data_root / row[key]).resolve(strict=True)
            if not path.is_file():
                raise FileNotFoundError(path)
            row[key] = str(path)
        image = catalog[Path(row["img_path"]).name]
        labels = set(image.get("extra", {}).get("user_tags", [])) & {"No-Light", "Green", "Red"}
        if labels != {row["light"]} or Path(row["depth_path"]).stem != row["frame_id"]:
            raise ValueError(f"Label or depth reference mismatch: {row['frame_id']}")
    counts = {split: dict(Counter(row["light"] for row in rows if row["split"] == split))
              for split in SPLIT_SIZES}
    if counts != report["counts"]:
        raise ValueError("Class counts differ from the final preparation record")
    return rows, coco, {"dataset_id": DATASET_ID, **hashes, "counts": counts}


def score(metrics, reference, metric_keys=METRICS):
    """Mean relative change, oriented so an improvement is positive in every task."""
    return mean((metrics[k] - reference[k]) / reference[k] * (1 if k == "light_macro_f1" else -1)
                for k in metric_keys)


def select(history, reference, metric_keys=METRICS):
    return max((row for row in history if 6 <= row["epoch"] <= EPOCHS),
               key=lambda row: (score(row, reference, metric_keys), -row["epoch"]))


def train_seed(seed, csv_path, coco, *, output_root=None, depth_source="gt", kpt_order="raw",
               model_options=None, near_depth_range=None, entrance_depth_settings=None, encoder_name=None,
               geometry_weights=None, external_signal=None, detection_start_epoch=None,
               external_signal_start_epoch=None, augmentation_profile=None, named_angle=False,
               entrance_near_range=None, metric_keys=METRICS, entrance_aux_dense_weight=None):
    folder = (output_root or RESULTS) / f"seed_{seed}"
    folder.mkdir(exist_ok=True)
    weights = folder / "epochs"
    weights.mkdir(exist_ok=True)
    state_path = folder / "resume.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.exists() else None
    history = state["history"] if state else []
    if state and state["epoch"] != len(history):
        raise RuntimeError(f"Invalid epoch state for seed {seed}")
    cfg = {**BASE_CFG, "seed": seed, "epochs": EPOCHS, "depth_source": depth_source, "kpt_order": kpt_order,
           "csv_path": str(csv_path), "coco_json": str(coco), "ckpt_dir": str(weights),
           "log_dir": str(folder)}
    if model_options is not None:
        cfg["model_options"] = model_options
        if model_options.get("entrance_regression"):
            cfg["depth_loss_name"] = "entrance-smooth-l1"
    if entrance_near_range is not None:
        cfg["entrance_near_range"] = entrance_near_range
    if entrance_aux_dense_weight is not None:
        cfg["entrance_aux_dense_weight"] = entrance_aux_dense_weight
    if encoder_name is not None:
        cfg["encoder_name"] = encoder_name
    if near_depth_range is not None:
        cfg["near_depth_range"] = near_depth_range
    if entrance_depth_settings is not None:
        cfg["entrance_depth_settings"] = entrance_depth_settings
    if geometry_weights is not None:
        cfg["geometry_weights"] = geometry_weights
    if external_signal is not None:
        cfg["external_signal"] = True
    if detection_start_epoch is not None:
        cfg["detection_start_epoch"] = detection_start_epoch
    if external_signal_start_epoch is not None:
        cfg["external_signal_start_epoch"] = external_signal_start_epoch
    if augmentation_profile is not None:
        cfg["augmentation_profile"] = augmentation_profile
    if named_angle:
        cfg["named_angle"] = True
    if state:
        # An interruption can leave a CSV row ahead of the last committed resume state.
        logs = folder / (run_name(cfg) + ".csv")
        rows = [row for row in read_rows(logs) if int(row["epoch"]) < state["epoch"]]
        if len(rows) != state["epoch"]:
            raise RuntimeError(f"Training CSV and resume state disagree for seed {seed}")
        if state["epoch"] < EPOCHS:
            logs.write_bytes(csv_data(rows))

    def save_epoch(epoch, model, optimizer, scheduler, validation, losses, seconds):
        if not all(validation.get(k) is not None and isfinite(validation[k]) for k in metric_keys):
            raise ValueError(f"Nonfinite validation metric at seed {seed}, epoch {epoch}")
        weights_path = weights / f"epoch_{epoch:03d}.pt"
        row = {"epoch": epoch, "validation": validation, "losses": losses, "seconds": seconds}
        history.append(row)
        save(weights_path, model.state_dict())
        save(state_path, {"epoch": epoch, "history": history, "model": model.state_dict(),
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
        write_json(folder / "validation.json", history)
        depth_label = "2-5m" if metric_keys == METRICS else "entrance 2-5m"
        print(f"seed {seed} | {epoch}/{EPOCHS} | 2pt {validation[metric_keys[0]]:.3f} deg | "
              f"{depth_label} {validation[metric_keys[1]]:.3f} m | macro F1 {validation[metric_keys[2]]:.4f}", flush=True)

    if len(history) < EPOCHS:
        train(cfg, resume=state, epoch_hook=save_epoch, external_signal=external_signal)
    write_json(folder / "validation.json", history)
    return history, weights, run_name(cfg)


def finalize(runs, csv_path, coco, *, output_root=None, reference=None, reference_hash=None,
             model_options=None, entrance_breakdown=False, angle_length_breakdown=False, named_angle=False):
    output_root = output_root or RESULTS
    if reference is None:
        reference = {k: mean(history[-1]["validation"][k] for history, _, _ in runs.values()) for k in METRICS}
    if not all(isfinite(v) and v > 0 for v in reference.values()):
        raise ValueError(f"Invalid epoch-100 reference: {reference}")
    lock = {"reference_epoch": EPOCHS, "eligible_epochs": [6, EPOCHS],
            "reference_validation_mean": reference, "selected": {}}
    if reference_hash is not None:
        lock["imported_reference_lock_sha256"] = reference_hash
    for seed, (history, weights, name) in runs.items():
        row = select([{"epoch": r["epoch"], **r["validation"]} for r in history], reference)
        checkpoint = weights / f"epoch_{row['epoch']:03d}.pt"
        # Preserve the imported checkpoint naming convention for evaluate_ckpt.
        selected = weights.parent / f"{name}_last.pt"
        lock["selected"][str(seed)] = {
            "epoch": row["epoch"], "relative_improvement_mean": score(row, reference),
            "validation": {key: row[key] for key in METRICS},
            "epoch_weights": str(checkpoint.relative_to(output_root)), "sha256": digest(checkpoint),
            "evaluation_weights": str(selected.relative_to(output_root)),
        }
    lock_path = output_root / "selection_lock.json"
    if lock_path.exists():
        if read_json(lock_path) != lock:
            raise RuntimeError("Validation selection differs from the locked run")
    else:
        write_json(lock_path, lock)

    rows = []
    for seed, entry in lock["selected"].items():
        selected = output_root / entry["evaluation_weights"]
        checkpoint = output_root / entry["epoch_weights"]
        if not selected.is_file() or digest(selected) != entry["sha256"]:
            temporary = selected.with_suffix(".tmp")
            temporary.write_bytes(checkpoint.read_bytes())
            temporary.replace(selected)
        result = evaluate_ckpt(str(selected), str(csv_path), str(coco), split="test", final_breakdown=True,
                               model_options=model_options, entrance_breakdown=entrance_breakdown,
                               angle_length_breakdown=angle_length_breakdown, named_angle=named_angle)
        rows.append({"seed": int(seed), "selected_epoch": entry["epoch"], **result})
    (output_root / "test_results.csv").write_bytes(csv_data(rows))
    mean_keys = [key for key in rows[0] if (key in METRICS or key in ("RMSE", "0-5m_RMSE",
                 "point_angle_nonshort_mae_deg", "light_acc", "kpt_px_canon", "objectness_f1",
                   "mean_iou", "height_mae_cm") or key.startswith(("entrance_", "angle_", "direct_angle_"))
                   or key.endswith(("_precision", "_recall", "_f1")))]
    write_json(output_root / "test_summary.json", {
        "dataset_id": DATASET_ID, "seeds": list(SEEDS), "test_images": SPLIT_SIZES["test"],
        "selected_epochs": {seed: entry["epoch"] for seed, entry in lock["selected"].items()},
        "test_mean": {key: mean(row[key] for row in rows) for key in mean_keys
                      if all(row[key] is not None and isfinite(row[key]) for row in rows)},
    })
    print(f"Completed evaluation: {output_root / 'test_summary.json'}", flush=True)
    return rows


def checked_test_results(folder, condition, lock):
    source, order = condition.split("/")
    rows = read_rows(folder / "test_results.csv")
    if [int(row["seed"]) for row in rows] != list(SEEDS):
        raise ValueError(f"Saved {condition} must have one test row per seed")
    for row in rows:
        entry = lock["selected"][row["seed"]]
        if (row["depth_source"] != source or row["kpt_order"] != order or row["split"] != "test"
                or int(row["n_samples"]) != SPLIT_SIZES["test"]
                or int(row["selected_epoch"]) != entry["epoch"]
                or digest(folder / entry["evaluation_weights"]) != entry["sha256"]):
            raise ValueError(f"Saved {condition} differs from its selected weights or test split")
    return rows


def saved_baseline(dataset, *, root=RESULTS):
    protocol = read_json(root / "protocol.json")
    expected = dict(dataset=dataset, seeds=list(SEEDS), epochs=EPOCHS,
                    precision="FP32", batch_size=32, depth_source="gt", kpt_order="raw")
    if any(protocol[key] != value for key, value in expected.items()):
        raise ValueError("Saved GT/raw data or training protocol differs from this comparison")
    lock_path = root / "selection_lock.json"
    lock = read_json(lock_path)
    reference = lock["reference_validation_mean"]
    registered = set(lock["selected"])
    if registered != set(map(str, SEEDS)) or lock["reference_epoch"] != EPOCHS:
        raise ValueError("Saved GT/raw is missing some reference runs")
    if set(reference) != set(METRICS) or not all(isfinite(v) and v > 0 for v in reference.values()):
        raise ValueError("Saved GT/raw does not contain a valid validation reference")
    for seed in SEEDS:
        validation = read_json(root / f"seed_{seed}/validation.json")
        if validation[-1]["epoch"] != EPOCHS:
            raise ValueError(f"Saved GT/raw validation is incomplete for seed {seed}")
    return checked_test_results(root, "gt/raw", lock), reference, digest(lock_path)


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
    manifest.write_bytes(csv_data(training))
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
        hashes[row["frame_id"]] = digest(row["teacher_path"])
    write_json(GRID / "teacher_coverage.json",
                        {"snapshot": snapshot.name, "train_frames": len(training),
                         "teacher_frames": len(training) - len(missing),
                         "skipped_insufficient_sensor_depth": sorted(missing), "labels_sha256": hashes,
                         "calibration_sha256": digest(teacher_dir / "_calib_log.json")})


def verify_teachers(rows, snapshot, *, grid=GRID):
    coverage = read_json(grid / "teacher_coverage.json")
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
        elif not path.is_file() or digest(path) != hashes.get(frame):
            raise ValueError(f"Teacher label is missing or changed: {frame}")


def report_comparison(results):
    rows = []
    summary = {}
    for condition, group in results.items():
        rows.extend({"condition": condition, **result} for result in group)
        primary = (*METRICS, "RMSE", "0-5m_RMSE", "point_angle_nonshort_mae_deg", "light_acc")
        keys = [k for k in group[0] if k in primary or k.endswith(("_precision", "_recall", "_f1"))]
        summary[condition] = {
            "selected_epochs": {str(r["seed"]): int(r["selected_epoch"]) for r in group},
            "mean": {k: mean(float(r[k]) for r in group) for k in keys},
            "seed_sd": {k: stdev(float(r[k]) for r in group) for k in keys},
        }
    (GRID / "comparison_test_results.csv").write_bytes(csv_data(rows))
    write_json(GRID / "comparison_test_summary.json",
                        {"dataset_id": DATASET_ID, "test_images": SPLIT_SIZES["test"],
                         "seeds": list(SEEDS), "conditions": summary})
    print(f"Four-condition comparison: {GRID / 'comparison_test_summary.json'}", flush=True)


def prepare_run(folder, rows, dataset, *, extra_sources=(), **settings):
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / "final_dataset.csv"
    inputs = csv_data(rows)
    sources = (*MODEL_FILES, "make_teacher_v3.py", *extra_sources)
    protocol = dict(dataset=dataset, seeds=list(SEEDS), epochs=EPOCHS, precision="FP32",
                    batch_size=BASE_CFG["batch_size"], effective_csv_sha256=sha256(inputs).hexdigest(),
                    source_sha256={name: digest(ROOT / name) for name in sources},
                    torch_version=str(torch.__version__), **settings)
    lock = folder / "protocol.json"
    if lock.exists():
        if read_json(lock) != protocol or digest(csv_path) != protocol["effective_csv_sha256"]:
            raise ValueError("The saved training configuration or input data differs from this run")
    else:
        csv_path.write_bytes(inputs)
        write_json(lock, protocol)
    return csv_path


def completed_condition(condition, reference_hash):
    folder = GRID / condition.replace("/", "_")
    if not (folder / "test_summary.json").is_file():
        return None
    lock = read_json(folder / "selection_lock.json")
    if lock["imported_reference_lock_sha256"] != reference_hash:
        raise ValueError(f"Saved {condition} uses a different validation reference")
    return checked_test_results(folder, condition, lock)


def run_conditions(requested, rows, coco, dataset, snapshot):
    if not (RESULTS / "test_summary.json").is_file():
        if "gt/raw" not in requested:
            raise ValueError("Complete --condition gt/raw first to establish the validation reference")
        csv_path = prepare_run(RESULTS, rows, dataset, depth_source="gt", kpt_order="raw")
        runs = {seed: train_seed(seed, csv_path, coco) for seed in SEEDS}
        finalize(runs, csv_path, coco)
    prior, reference, reference_hash = saved_baseline(dataset)
    saved = {"gt/raw": prior}
    if requested == ("gt/raw",):
        print(f"GT/raw completed: {RESULTS / 'test_summary.json'}", flush=True)
        return

    for row in rows:
        row["teacher_path"] = (str(GRID / "teachers" / (row["frame_id"] + ".npy"))
                               if row["split"] == "train" else "")
    csv_path = prepare_run(GRID, rows, dataset, reference_lock_sha256=reference_hash)
    teachers_ready = False
    for condition in CONDITIONS[1:]:
        result = completed_condition(condition, reference_hash)
        if result is not None:
            saved[condition] = result
            if condition in requested:
                print(f"Reusing completed {condition}", flush=True)
            continue
        if condition not in requested:
            continue
        source, order = condition.split("/")
        if source == "pseudo" and not teachers_ready:
            if (GRID / "teacher_coverage.json").is_file():
                verify_teachers(rows, snapshot)
            else:
                prepare_teachers(rows, snapshot)
            teachers_ready = True
        folder = GRID / f"{source}_{order}"
        folder.mkdir(exist_ok=True)
        print(f"Training condition: {condition}", flush=True)
        runs = {seed: train_seed(seed, csv_path, coco, output_root=folder,
                                depth_source=source, kpt_order=order) for seed in SEEDS}
        saved[condition] = finalize(runs, csv_path, coco, output_root=folder,
                                    reference=reference, reference_hash=reference_hash)
    if len(saved) == len(CONDITIONS):
        report_comparison(saved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = ROOT / "data" if (ROOT / "data").is_dir() else ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower, choices=("all", *CONDITIONS),
                        help="Select one or more conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Verify inputs without starting training")
    args = parser.parse_args()
    choices = set(args.condition or ("all",))
    if "all" in choices and len(choices) > 1:
        parser.error("Use all on its own, or list the individual conditions")
    requested = CONDITIONS if "all" in choices else tuple(condition for condition in CONDITIONS if condition in choices)
    rows, coco, dataset = final_inputs(args.data_root.resolve())
    reference_ready = (RESULTS / "test_summary.json").is_file()
    snapshot = teacher_snapshot() if any(condition.startswith("pseudo/") for condition in requested) else None
    if args.verify:
        if reference_ready:
            saved_baseline(dataset)
        print(json.dumps({"dataset": dataset, "requested_conditions": requested, "seeds": SEEDS,
                          "epochs": EPOCHS, "precision": "FP32", "batch_size": BASE_CFG["batch_size"],
                          "baseline_reference_ready": reference_ready,
                          "teacher_snapshot": snapshot.name if snapshot else None}, indent=2))
        return
    if not reference_ready and "gt/raw" not in requested:
        parser.error("Complete --condition gt/raw first to establish the validation reference")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    local = ROOT / ".local"
    local.mkdir(exist_ok=True)
    with FileLock(str(local / "final_import_training.lock"), timeout=0):
        run_conditions(requested, rows, coco, dataset, snapshot)


if __name__ == "__main__":
    main()
