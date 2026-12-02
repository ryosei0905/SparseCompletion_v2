"""Train the unchanged imported V3 GT/raw architecture under the shared final protocol."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from math import isfinite
import os
from pathlib import Path
from statistics import mean

from filelock import FileLock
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


def score(metrics, reference):
    """Mean relative change, oriented so an improvement is positive in every task."""
    return mean((metrics[k] - reference[k]) / reference[k] * (1 if k == "light_macro_f1" else -1)
                for k in METRICS)


def select(history, reference):
    return max((row for row in history if 6 <= row["epoch"] <= EPOCHS),
               key=lambda row: (score(row, reference), -row["epoch"]))


def train_seed(seed, csv_path, coco, *, output_root=None, training_options=None):
    folder = (output_root or RESULTS) / f"seed_{seed}"
    folder.mkdir(exist_ok=True)
    weights = folder / "epochs"
    weights.mkdir(exist_ok=True)
    state_path = folder / "resume.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True) if state_path.exists() else None
    history = state["history"] if state else []
    if state and state["epoch"] != len(history):
        raise RuntimeError(f"Invalid epoch state for seed {seed}")
    cfg = {**BASE_CFG, "seed": seed, "epochs": EPOCHS, "depth_source": "gt", "kpt_order": "raw",
           "csv_path": str(csv_path), "coco_json": str(coco), "ckpt_dir": str(weights),
           "log_dir": str(folder), **(training_options or {})}
    if state:
        # An interruption can leave a CSV row ahead of the last committed resume state.
        logs = folder / (run_name(cfg) + ".csv")
        rows = [row for row in read_rows(logs) if int(row["epoch"]) < state["epoch"]]
        if len(rows) != state["epoch"]:
            raise RuntimeError(f"Training CSV and resume state disagree for seed {seed}")
        if state["epoch"] < EPOCHS:
            logs.write_bytes(csv_data(rows))

    def save_epoch(epoch, model, optimizer, scheduler, validation, losses, seconds):
        if not all(isfinite(validation[k]) for k in METRICS):
            raise ValueError(f"Nonfinite validation metric at seed {seed}, epoch {epoch}")
        weights_path = weights / f"epoch_{epoch:03d}.pt"
        row = {"epoch": epoch, "validation": validation, "losses": losses, "seconds": seconds}
        history.append(row)
        save(weights_path, model.state_dict())
        save(state_path, {"epoch": epoch, "history": history, "model": model.state_dict(),
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
        write_json(folder / "validation.json", history)
        print(f"seed {seed} | {epoch}/{EPOCHS} | 2pt {validation[METRICS[0]]:.3f} deg | "
              f"2-5m {validation[METRICS[1]]:.3f} m | macro F1 {validation[METRICS[2]]:.4f}", flush=True)

    if len(history) < EPOCHS:
        train(cfg, resume=state, epoch_hook=save_epoch)
    write_json(folder / "validation.json", history)
    return history, weights, run_name(cfg)


def finalize(runs, csv_path, coco, *, output_root=None, reference=None, reference_id=None, evaluator=None):
    output_root = output_root or RESULTS
    if reference is None:
        reference = {k: mean(history[-1]["validation"][k] for history, _, _ in runs.values()) for k in METRICS}
    if not all(isfinite(v) and v > 0 for v in reference.values()):
        raise ValueError(f"Invalid epoch-100 reference: {reference}")
    lock = {"reference_epoch": EPOCHS, "eligible_epochs": [6, EPOCHS],
            "reference_validation_mean": reference, "selected": {}}
    if reference_id is not None:
        lock["reference_id"] = reference_id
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
        result = (evaluator or evaluate_ckpt)(str(selected), str(csv_path), str(coco), split="test",
                                             final_breakdown=True)
        rows.append({"seed": int(seed), "selected_epoch": entry["epoch"], **result})
    (output_root / "test_results.csv").write_bytes(csv_data(rows))
    mean_keys = [key for key in rows[0] if (key in METRICS or key in ("RMSE", "0-5m_RMSE",
                 "point_angle_nonshort_mae_deg", "light_acc", "kpt_px_canon", "objectness_f1",
                 "mean_iou", "height_mae_cm", "external_light_acc", "external_light_bal_acc")
                 or key.endswith(("_precision", "_recall", "_f1")))]
    write_json(output_root / "test_summary.json", {
        "dataset_id": DATASET_ID, "seeds": list(SEEDS), "test_images": SPLIT_SIZES["test"],
        "selected_epochs": {seed: entry["epoch"] for seed, entry in lock["selected"].items()},
        "test_mean": {key: mean(row[key] for row in rows) for key in mean_keys
                      if all(row[key] is not None and isfinite(row[key]) for row in rows)},
    })
    print(f"Completed evaluation: {output_root / 'test_summary.json'}", flush=True)


def default_data_root():
    data_view = ROOT / "data"
    return data_view if data_view.is_dir() else ROOT.parent / "SparseCompletion_data"


def configure_fp32():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def prepare_run(rows, dataset, output_root, *, settings=None, extra_sources=()):
    csv_path = output_root / "final_dataset.csv"
    inputs = csv_data(rows)
    protocol = dict(dataset=dataset, seeds=list(SEEDS), epochs=EPOCHS, precision="FP32",
                    depth_source="gt", kpt_order="raw", batch_size=BASE_CFG["batch_size"],
                    source_sha256={name: digest(ROOT / name) for name in (*MODEL_FILES, *extra_sources)},
                    effective_csv_sha256=sha256(inputs).hexdigest(),
                    torch_version=str(torch.__version__))
    protocol.update(settings or {})
    config_path = output_root / "protocol.json"
    if config_path.exists():
        if read_json(config_path) != protocol or digest(csv_path) != protocol["effective_csv_sha256"]:
            raise RuntimeError("The current protocol or inputs differ from the existing run")
    else:
        csv_path.write_bytes(inputs)
        write_json(config_path, protocol)
    return csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=default_data_root())
    parser.add_argument("--verify", action="store_true", help="Check the dataset without starting training")
    args = parser.parse_args()
    rows, coco, dataset = final_inputs(args.data_root.resolve())
    if args.verify:
        print(json.dumps(dataset, indent=2))
        return
    configure_fp32()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with FileLock(str(RESULTS / "run.lock"), timeout=0):
        csv_path = prepare_run(rows, dataset, RESULTS)
        runs = {seed: train_seed(seed, csv_path, coco) for seed in SEEDS}
        finalize(runs, csv_path, coco)


if __name__ == "__main__":
    main()
