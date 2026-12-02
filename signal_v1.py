"""Train the signal V1 control across GT/pseudo and raw/canonical on final."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from filelock import FileLock
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import LIGHT_MAP
from evaluate_v3 import evaluate_ckpt, signal_metrics
import final_baseline as common


EXPERIMENT = "signal_recognition_v1"
CONDITIONS = ("gt/raw", "gt/canonical", "pseudo/raw", "pseudo/canonical")
SOURCE_COMMIT = "52eaa9d6586ba2c619badb75d240554f4c984e3c"
OUTPUT_ROOT = common.ROOT / ".local/signal_recognition_v1"
IMPORT_GRID = common.ROOT / ".local/final_import_grid_100_fp32"
MODEL_OPTIONS = {"predict_height": False, "predict_bbox": True}
TRAINING_OPTIONS = {"angle_weight": 0.1, "model_options": MODEL_OPTIONS}
EXTERNAL_ID = "reviewed_imvisible_2026-11-19_v1"
EXTERNAL_TEST_COUNTS = {"No-Light": 420, "Green": 380, "Red": 244}


class ExternalSignalTest(Dataset):
    def __init__(self, records, image_dir):
        self.records = records
        self.image_dir = image_dir

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.image_dir / record["file"]) as source:
            if source.size != (256, 512):
                raise ValueError(f"Unexpected ImVisible image size: {record['file']}")
            rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.
        return torch.from_numpy(rgb).permute(2, 0, 1), LIGHT_MAP[record["light"]]


def external_inputs(data_root, final_rows):
    manifest_path = data_root / "annotations/imvisible_reviewed/records.json"
    manifest = common.read_json(manifest_path)
    if manifest["dataset_id"] != EXTERNAL_ID:
        raise ValueError(f"Unexpected ImVisible dataset ID: {manifest['dataset_id']}")
    image_dir = data_root / "shared_data" / EXTERNAL_ID / "images"
    final_pixels = {row["pixel_sha256"] for row in final_rows}
    test = []
    for record in manifest["records"]:
        if record["split"] != "test":
            continue
        name = record["file"]
        if Path(name).name != name or record["pixel_sha256"] in final_pixels:
            raise ValueError(f"Unsafe filename or shared pixel hash with final: {name}")
        if common.digest(image_dir / name) != record["file_sha256"]:
            raise ValueError(f"ImVisible image hash changed: {name}")
        test.append(record)
    counts = dict(Counter(row["light"] for row in test))
    if counts != EXTERNAL_TEST_COUNTS or len({row["file"] for row in test}) != len(test):
        raise ValueError(f"Unexpected ImVisible test cohort: {counts}")
    dataset = ExternalSignalTest(test, image_dir)
    identity = {"dataset_id": EXTERNAL_ID, "split": "test", "counts": counts,
                "records_sha256": common.digest(manifest_path)}
    return dataset, identity


def baseline_reference(dataset):
    path = common.RESULTS / "selection_lock.json"
    if not path.is_file():
        return None
    lock = common.read_json(path)
    protocol = common.read_json(common.RESULTS / "protocol.json")
    expected = dict(dataset=dataset, seeds=list(common.SEEDS), epochs=common.EPOCHS,
                    precision="FP32", batch_size=32, depth_source="gt", kpt_order="raw")
    if any(protocol[key] != value for key, value in expected.items()):
        raise ValueError("The imported reference protocol differs from the current final comparison")
    if lock["reference_epoch"] != common.EPOCHS or set(lock["selected"]) != set(map(str, common.SEEDS)):
        raise ValueError("The imported reference is missing its complete three-seed selection")
    last = []
    for seed in common.SEEDS:
        records = common.read_json(common.RESULTS / f"seed_{seed}/validation.json")
        if [record["epoch"] for record in records] != list(range(1, common.EPOCHS + 1)):
            raise ValueError(f"The imported reference is missing validation epochs for seed {seed}")
        last.append(records[-1]["validation"])
    reference = {name: mean(row[name] for row in last) for name in common.METRICS}
    if reference != lock["reference_validation_mean"] or not all(isfinite(v) and v > 0 for v in reference.values()):
        raise ValueError("The imported reference values do not match its validation history")
    return reference, common.digest(path)


def checked_test_results(folder, condition, lock):
    source, order = condition.split("/")
    rows = common.read_rows(folder / "test_results.csv")
    if [int(row["seed"]) for row in rows] != list(common.SEEDS):
        raise ValueError(f"Expected one test row per seed for {condition}")
    for row in rows:
        entry = lock["selected"][row["seed"]]
        if (row["depth_source"] != source or row["kpt_order"] != order or row["split"] != "test"
                or int(row["n_samples"]) != common.SPLIT_SIZES["test"]
                or int(row["selected_epoch"]) != entry["epoch"]
                or common.digest(folder / entry["evaluation_weights"]) != entry["sha256"]):
            raise ValueError(f"Test or selected weights differ for {condition}, seed {row['seed']}")
    return rows


def imported_comparison(dataset, reference_hash):
    protocol = common.read_json(IMPORT_GRID / "protocol.json")
    expected = dict(dataset=dataset, seeds=list(common.SEEDS), epochs=common.EPOCHS, precision="FP32",
                    batch_size=32, reference_lock_sha256=reference_hash)
    if any(protocol[key] != value for key, value in expected.items()):
        raise ValueError("The imported four-condition comparison uses a different protocol")
    results = {}
    folders = {"gt/raw": common.RESULTS}
    folders.update({condition: IMPORT_GRID / condition.replace("/", "_") for condition in CONDITIONS[1:]})
    for condition, folder in folders.items():
        lock = common.read_json(folder / "selection_lock.json")
        if condition != "gt/raw" and lock["imported_reference_lock_sha256"] != reference_hash:
            raise ValueError(f"Imported {condition} uses a different validation reference")
        results[condition] = checked_test_results(folder, condition, lock)
    return results


def shared_teachers(rows):
    """Resolve exactly the pseudo targets used by the imported comparison."""
    path = IMPORT_GRID / "teacher_coverage.json"
    coverage = common.read_json(path)
    training = {row["frame_id"] for row in rows if row["split"] == "train"}
    hashes = coverage["labels_sha256"]
    skipped = set(coverage["skipped_insufficient_sensor_depth"])
    labelled = set(hashes)
    if (labelled & skipped or (labelled | skipped) != training
            or len(hashes) != coverage["teacher_frames"] or len(training) != coverage["train_frames"]):
        raise ValueError("Imported teacher coverage does not match the final training split")
    teacher_dir = IMPORT_GRID / "teachers"
    teachers = {}
    for frame, expected in hashes.items():
        label = teacher_dir / (frame + ".npy")
        if common.digest(label) != expected:
            raise ValueError(f"Imported teacher label changed: {frame}")
        teachers[frame] = str(label)
    return teachers, {"snapshot": coverage["snapshot"], "coverage_sha256": common.digest(path),
                      "train_images_with_teacher": len(hashes)}


@torch.inference_mode()
def evaluate_external(model, device, data):
    matrix = torch.zeros(3, 3, dtype=torch.long)
    model.eval()
    for rgb, truth in DataLoader(data, batch_size=8, shuffle=False):
        predicted = model(rgb.to(device))["light"].argmax(dim=1).cpu()
        matrix += torch.bincount(3 * truth + predicted, minlength=9).reshape(3, 3)
    return {"external_" + key: value for key, value in signal_metrics(matrix).items()}


def report_comparison(results, imported):
    fields = (*common.METRICS, "RMSE", "0-5m_RMSE", "point_angle_nonshort_mae_deg",
              "kpt_px_canon", "light_acc", "objectness_f1",
              *(f"light_{label}_{metric}" for label in LIGHT_MAP for metric in ("precision", "recall", "f1")))
    paired = []
    summary = {}
    for condition in CONDITIONS:
        if condition not in results:
            continue
        before = {int(row["seed"]): row for row in imported[condition]}
        after = {int(row["seed"]): row for row in results[condition]}
        group = []
        for seed in common.SEEDS:
            old, new = before[seed], after[seed]
            row = {"condition": condition, "seed": seed, "import_epoch": int(old["selected_epoch"]),
                   "v1_epoch": int(new["selected_epoch"])}
            for key in fields:
                left, right = float(old[key]), float(new[key])
                row.update({"import_" + key: left, "v1_" + key: right, "delta_" + key: right - left})
            group.append(row)
        paired.extend(group)
        summary[condition] = {
            "import_mean": {key: mean(row["import_" + key] for row in group) for key in fields},
            "v1_mean": {key: mean(row["v1_" + key] for row in group) for key in fields},
            "paired_delta_mean": {key: mean(row["delta_" + key] for row in group) for key in fields},
            "paired_delta_sd": {key: stdev(row["delta_" + key] for row in group) for key in fields},
        }
    (OUTPUT_ROOT / "comparison_with_import.csv").write_bytes(common.csv_data(paired))
    common.write_json(OUTPUT_ROOT / "comparison_with_import.json", {
        "dataset_id": common.DATASET_ID, "test_images": common.SPLIT_SIZES["test"],
        "seeds": list(common.SEEDS), "delta": "signal_v1_minus_import", "conditions": summary,
    })


def run_conditions(requested, rows, coco, dataset, external, external_identity, reference, imported,
                   teachers, teacher_identity):
    values, lock_hash = reference
    reference_id = {"condition": "imported_v3_gt_raw", "selection_lock_sha256": lock_hash}

    def evaluate(path, *args, **kwargs):
        def external_and_deployment(model, device):
            del model.bbox_head
            result = evaluate_external(model, device, external)
            common.save(Path(path).with_name("deployment_four_output.pt"), model.state_dict())
            return result

        return evaluate_ckpt(path, *args, **kwargs, model_options=MODEL_OPTIONS,
                             extra_evaluation=external_and_deployment)

    results = {}
    for condition in CONDITIONS:
        folder = OUTPUT_ROOT / condition.replace("/", "_")
        source, order = condition.split("/")
        if condition in requested:
            folder.mkdir(exist_ok=True)
            manifest = [
                dict(row, teacher_path=teachers.get(row["frame_id"], "")
                     if source == "pseudo" and row["split"] == "train" else "")
                for row in rows
            ]
            settings = dict(condition=EXPERIMENT, source_commit=SOURCE_COMMIT, external_train_batch=0,
                            augmentation=False, external_test=external_identity, **TRAINING_OPTIONS,
                            depth_source=source, kpt_order=order, reference_id=reference_id,
                            teacher=teacher_identity if source == "pseudo" else None)
            csv_path = common.prepare_run(manifest, dataset, folder, settings=settings,
                                          extra_sources=("signal_v1.py",))
            if not (folder / "test_summary.json").is_file():
                print(f"Training condition: {condition}", flush=True)
                training = dict(TRAINING_OPTIONS, depth_source=source, kpt_order=order)
                runs = {seed: common.train_seed(seed, csv_path, coco, output_root=folder,
                                               training_options=training) for seed in common.SEEDS}
                common.finalize(runs, csv_path, coco, output_root=folder, reference=values,
                                reference_id=reference_id, evaluator=evaluate)
            else:
                print(f"Reusing completed {condition}", flush=True)
        if (folder / "test_summary.json").is_file():
            lock = common.read_json(folder / "selection_lock.json")
            protocol = common.read_json(folder / "protocol.json")
            if (lock["reference_id"] != reference_id or protocol["dataset"] != dataset
                    or protocol["external_test"] != external_identity):
                raise ValueError(f"Saved {condition} uses a different evaluation protocol")
            results[condition] = checked_test_results(folder, condition, lock)
    report_comparison(results, imported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=common.default_data_root())
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=("all", *CONDITIONS), help="Select one or more conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Check the data and reference without training")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    rows, coco, dataset = common.final_inputs(data_root)
    external, external_identity = external_inputs(data_root, rows)
    reference = baseline_reference(dataset)
    if reference is None:
        parser.error("Complete the imported four-condition run before running its paired V1 comparison")
    choices = set(args.condition or ("all",))
    if "all" in choices and len(choices) > 1:
        parser.error("Use all on its own, or list the individual conditions")
    requested = CONDITIONS if "all" in choices else tuple(c for c in CONDITIONS if c in choices)
    imported = imported_comparison(dataset, reference[1])
    teachers, teacher_identity = shared_teachers(rows) if any(c.startswith("pseudo/") for c in requested) else ({}, None)
    if args.verify:
        print(json.dumps({"condition": EXPERIMENT, "requested_conditions": requested, "final": dataset,
                          "epochs": common.EPOCHS, "seeds": common.SEEDS, "batch_size": common.BASE_CFG["batch_size"],
                          "precision": "FP32", "external_test": external_identity, "imported_conditions": list(imported),
                          "teacher": teacher_identity}, indent=2))
        return
    common.configure_fp32()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT_ROOT / "run.lock"), timeout=0):
        run_conditions(requested, rows, coco, dataset, external, external_identity, reference, imported,
                       teachers, teacher_identity)


if __name__ == "__main__":
    main()
