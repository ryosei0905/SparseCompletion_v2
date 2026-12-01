"""Signal recognition V1: reproduce the V14 GT/raw control on final."""

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from filelock import FileLock
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import LIGHT_MAP
from evaluate_v3 import evaluate_ckpt, signal_metrics
import final_baseline as common


CONDITION = "signal_recognition_v1"
SOURCE_COMMIT = "52eaa9d6586ba2c619badb75d240554f4c984e3c"
OUTPUT_ROOT = common.ROOT / ".local/signal_recognition_v1"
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


@torch.inference_mode()
def evaluate_external(model, device, data):
    matrix = torch.zeros(3, 3, dtype=torch.long)
    model.eval()
    for rgb, truth in DataLoader(data, batch_size=8, shuffle=False):
        predicted = model(rgb.to(device))["light"].argmax(dim=1).cpu()
        matrix += torch.bincount(3 * truth + predicted, minlength=9).reshape(3, 3)
    return {"external_" + key: value for key, value in signal_metrics(matrix).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=common.default_data_root())
    parser.add_argument("--verify", action="store_true", help="Check the data and reference without training")
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    rows, coco, dataset = common.final_inputs(data_root)
    external, external_identity = external_inputs(data_root, rows)
    reference = baseline_reference(dataset)
    if args.verify:
        print(json.dumps({"condition": CONDITION, "final": dataset, "external_test": external_identity,
                          "imported_reference_ready": reference is not None}, indent=2))
        return
    common.configure_fp32()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT_ROOT / "run.lock"), timeout=0):
        settings = dict(condition=CONDITION, source_commit=SOURCE_COMMIT, external_train_batch=0,
                        augmentation=False, external_test=external_identity, **TRAINING_OPTIONS)
        csv_path = common.prepare_run(rows, dataset, OUTPUT_ROOT, settings=settings,
                                      extra_sources=("signal_v1.py",))
        runs = {seed: common.train_seed(seed, csv_path, coco, output_root=OUTPUT_ROOT,
                                       training_options=TRAINING_OPTIONS) for seed in common.SEEDS}
        reference = baseline_reference(dataset)
        if reference is None:
            raise RuntimeError("V1 training is saved. Complete the imported baseline before selecting and testing V1.")
        values, lock_hash = reference

        def evaluate(path, *args, **kwargs):
            def external_and_deployment(model, device):
                del model.bbox_head
                result = evaluate_external(model, device, external)
                common.save(Path(path).with_name("deployment_four_output.pt"), model.state_dict())
                return result

            return evaluate_ckpt(path, *args, **kwargs, model_options=MODEL_OPTIONS,
                                 extra_evaluation=external_and_deployment)

        common.finalize(runs, csv_path, coco, output_root=OUTPUT_ROOT, reference=values,
                        reference_id={"condition": "imported_v3_gt_raw", "selection_lock_sha256": lock_hash},
                        evaluator=evaluate)


if __name__ == "__main__":
    main()
