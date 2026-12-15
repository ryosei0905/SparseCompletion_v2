"""Compare the reviewed ImVisible 4 Red / 4 Green / 8 No-Light signal batch."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import mean

from filelock import FileLock
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import aux_ablation as aux
import final_baseline as baseline
from augmentation_v1 import CONTROL_REVISION, MODEL_OPTIONS, controls
from dataset import IMG_SIZE, LIGHT_MAP
from evaluate_v3 import signal_metrics
from model import MultiTaskNet


OUTPUT = baseline.ROOT / ".local/signal_imvisible_v2"
V1_OUTPUT = baseline.ROOT / ".local/signal_imvisible_v1"
V1_REVISION = "1f62b73992975de827361ed2dfeae5276c9fa363"
V1 = "imvisible-red-green"
CONTROL = "final-only"
TREATMENT = "imvisible-red-green-no-light"
DATASET_ID = "reviewed_imvisible_2026-11-19_v1"
V1_PER_CLASS = 8
EXTERNAL_PER_CLASS = {"Red": 4, "Green": 4, "No-Light": 8}
EXTERNAL_WEIGHT = 0.5
TRAIN_COUNTS = {"Red": 853, "Green": 1332, "No-Light": 1468}
TEST_COUNTS = {"No-Light": 420, "Red": 244, "Green": 380}


class SignalImages(Dataset):
    def __init__(self, records, image_dir):
        self.records = records
        self.image_dir = image_dir

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        record = self.records[i]
        with Image.open(self.image_dir / record["file"]) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(image).permute(2, 0, 1), LIGHT_MAP[record["light"]]


def external_inputs(data_root, final_rows):
    manifest = data_root / "annotations/imvisible_reviewed/records.json"
    data = baseline.read_json(manifest)
    if data["dataset_id"] != DATASET_ID:
        raise ValueError("The reviewed ImVisible version differs")
    image_dir = data_root / "shared_data" / DATASET_ID / "images"
    train, test = [], []
    sessions, pixels, files = {}, {}, set()
    final_pixels = {row["pixel_sha256"] for row in final_rows}
    for record in data["records"]:
        name, split, key = record["file"], record["split"], record["pixel_sha256"]
        if (Path(name).name != name or name in files or key in final_pixels
                or sessions.setdefault(record["session"], split) != split
                or pixels.setdefault(key, split) != split):
            raise ValueError(f"Repeated name or cross-split image/session: {name}")
        files.add(name)
        if split == "train" and record["light"] in TRAIN_COUNTS:
            train.append(record)
        elif split == "test":
            test.append(record)

    for group, counts in ((train, TRAIN_COUNTS), (test, TEST_COUNTS)):
        if Counter(r["light"] for r in group) != counts:
            raise ValueError(f"Unexpected ImVisible class counts. Expected {counts}")
        for record in group:
            path = image_dir / record["file"]
            if baseline.digest(path) != record["file_sha256"]:
                raise ValueError(f"ImVisible file changed: {path}")
            with Image.open(path) as source:
                if source.size != IMG_SIZE[::-1]:
                    raise ValueError(f"ImVisible image must already match the model input size: {path}")
    identity = dict(dataset_id=DATASET_ID, manifest_sha256=baseline.digest(manifest),
                    eligible_train=TRAIN_COUNTS, test=TEST_COUNTS)
    return SignalImages(train, image_dir), SignalImages(test, image_dir), identity


class SignalBatchSampler:
    def __init__(self, dataset, steps, seed):
        self.steps = steps
        self.seed = seed
        self.epoch = 0
        self.indices = {label: [i for i, row in enumerate(dataset.records) if row["light"] == label]
                        for label in TRAIN_COUNTS}

    def __iter__(self):
        rng = random.Random(self.seed * 1000 + self.epoch)
        no_light_rng = random.Random(f"{self.seed}:{self.epoch}:No-Light")
        for _ in range(self.steps):
            # Retain half of V1's Red and Green draws at every update.
            red = rng.sample(self.indices["Red"], V1_PER_CLASS)[:EXTERNAL_PER_CLASS["Red"]]
            green = rng.sample(self.indices["Green"], V1_PER_CLASS)[:EXTERNAL_PER_CLASS["Green"]]
            no_light = no_light_rng.sample(self.indices["No-Light"], EXTERNAL_PER_CLASS["No-Light"])
            yield red + green + no_light

    def __len__(self):
        return self.steps


class ExternalSignalTraining:
    def __init__(self, dataset, steps, seed):
        self.sampler = SignalBatchSampler(dataset, steps, seed)
        self.loader = DataLoader(dataset, batch_sampler=self.sampler, num_workers=2,
                                 persistent_workers=True, generator=torch.Generator().manual_seed(seed))

    def batches(self, epoch):
        self.sampler.epoch = epoch
        return iter(self.loader)

    def loss(self, model, batch, device):
        rgb, labels = (tensor.to(device) for tensor in batch)
        normalizers = [layer for layer in model.encoder.modules()
                       if isinstance(layer, nn.modules.batchnorm._BatchNorm) and layer.training]
        for layer in normalizers:
            layer.eval()
        try:
            # Keep subsequent self-data stochastic layers on the same RNG sequence.
            devices = [rgb.device.index] if rgb.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                logits = model.forward_light(rgb)
        finally:
            for layer in normalizers:
                layer.train()
        return EXTERNAL_WEIGHT * F.cross_entropy(logits, labels)


@torch.inference_mode()
def evaluate_signal(model, loader, device):
    matrix = torch.zeros((3, 3), dtype=torch.long)
    for images, truth in loader:
        predicted = model.forward_light(images.to(device)).argmax(dim=1).cpu()
        matrix += torch.bincount(3 * truth + predicted, minlength=9).reshape(3, 3)
    return signal_metrics(matrix)


def external_tests(dataset, condition, output, *, folders=None):
    loader = DataLoader(dataset, batch_size=8, num_workers=2, persistent_workers=True)
    device = baseline.BASE_CFG["device"]
    reports = {}
    if folders is None:
        folders = {CONTROL: aux.OUTPUT / "main-only" / condition.replace("/", "_"), TREATMENT: output}
    for name, folder in folders.items():
        lock = baseline.read_json(folder / "selection_lock.json")
        model = MultiTaskNet(encoder_name=baseline.BASE_CFG["encoder_name"], pretrained=False,
                             max_objects=baseline.BASE_CFG["max_objects"], **MODEL_OPTIONS).to(device).eval()
        reports[name] = []
        for seed in baseline.SEEDS:
            entry = lock["selected"][str(seed)]
            model.load_state_dict(torch.load(folder / entry["evaluation_weights"],
                                             map_location=device, weights_only=True))
            reports[name].append(dict(seed=seed, selected_epoch=entry["epoch"],
                                      **evaluate_signal(model, loader, device)))
    rows = [{"model": name, **row} for name, group in reports.items() for row in group]
    (output / "external_test_results.csv").write_bytes(baseline.csv_data(rows))
    return reports


def signal_report(reports):
    groups = {}
    for name, rows in reports.items():
        records = []
        for row in rows:
            cm = json.loads(row["light_cm"]) if isinstance(row["light_cm"], str) else row["light_cm"]
            record = {key: float(value) for key, value in row.items()
                      if key in ("light_macro_f1", "light_acc", "light_bal_acc")
                      or (key.startswith("light_") and key.endswith(("_precision", "_recall", "_f1")))}
            record.update(seed=int(row["seed"]), selected_epoch=int(row["selected_epoch"]), confusion_matrix=cm,
                          red_as_green=cm[LIGHT_MAP["Red"]][LIGHT_MAP["Green"]],
                          no_light_as_green=cm[LIGHT_MAP["No-Light"]][LIGHT_MAP["Green"]])
            records.append(record)
        groups[name] = {"per_seed": records, "mean": {
            key: mean(row[key] for row in records) for key in records[0]
            if key not in ("seed", "selected_epoch", "confusion_matrix")}}
    return groups


def completed_v1(condition, expected, external):
    folder = V1_OUTPUT / condition.replace("/", "_")
    if not (folder / "signal_comparison.json").is_file():
        return None
    protocol = baseline.read_json(folder / "protocol.json")
    expected_external = {**external, "eligible_train": {c: TRAIN_COUNTS[c] for c in ("Red", "Green")}}
    if (any(protocol.get(k) != v for k, v in expected.items())
            or protocol["external"] != expected_external
            or protocol["external_per_class"] != V1_PER_CLASS):
        raise ValueError(f"Saved V1 results use a different protocol for {condition}")
    lock = baseline.read_json(folder / "selection_lock.json")
    if lock["imported_reference_lock_sha256"] != expected["reference_lock_sha256"]:
        raise ValueError(f"Saved V1 weights use a different reference for {condition}")
    own = baseline.checked_test_results(folder, condition, lock)
    outside = [r for r in baseline.read_rows(folder / "external_test_results.csv") if r["model"] == V1]
    if [(r["seed"], r["selected_epoch"]) for r in outside] != [(r["seed"], r["selected_epoch"]) for r in own]:
        raise ValueError(f"Saved V1 external evaluation does not match the selected weights for {condition}")
    return own, outside


def run(condition, rows, coco, dataset, train_images, test_images, identity, reference, reference_hash,
        control, control_hash, teacher_hash):
    source, order = condition.split("/")
    output = OUTPUT / condition.replace("/", "_")
    settings = dict(
        depth_source=source, kpt_order=order, model_options=MODEL_OPTIONS, augmentation_profile=None,
        teacher_coverage_sha256=teacher_hash,
        control_commit=CONTROL_REVISION, control_test_sha256=control_hash,
        external_weight=EXTERNAL_WEIGHT, reference_lock_sha256=reference_hash,
    )
    v1 = completed_v1(condition, dict(dataset=dataset, **settings), identity)
    csv_path = baseline.prepare_run(
        output, rows, dataset, extra_sources=("signal_imvisible.py", "augmentation.py",
                                              "augmentation_v1.py", "aux_ablation.py"),
        external=identity, external_per_class=EXTERNAL_PER_CLASS, **settings,
    )
    if not (output / "test_summary.json").is_file():
        print(f"Training {TREATMENT} | {condition}", flush=True)
        steps = baseline.SPLIT_SIZES["train"] // baseline.BASE_CFG["batch_size"]
        runs = {}
        for seed in baseline.SEEDS:
            external = ExternalSignalTraining(train_images, steps, seed)
            runs[seed] = baseline.train_seed(seed, csv_path, coco, output_root=output,
                                             depth_source=source, kpt_order=order,
                                             model_options=MODEL_OPTIONS, external_signal=external)
            del external
        baseline.finalize(runs, csv_path, coco, output_root=output, reference=reference,
                          reference_hash=reference_hash, model_options=MODEL_OPTIONS)
    else:
        print(f"Reusing completed {TREATMENT} | {condition}", flush=True)
    lock = baseline.read_json(output / "selection_lock.json")
    if lock["imported_reference_lock_sha256"] != reference_hash:
        raise ValueError("Saved signal experiment uses a different validation reference")
    results = baseline.checked_test_results(output, condition, lock)
    final = {CONTROL: control, TREATMENT: results}
    if (output / "signal_comparison.json").is_file():
        outside = {}
        for row in baseline.read_rows(output / "external_test_results.csv"):
            outside.setdefault(row["model"], []).append(row)
    else:
        outside = external_tests(test_images, condition, output)
    if v1 is not None:
        final[V1], outside[V1] = v1
        paired_output = output / "vs_v1"
        paired_output.mkdir(exist_ok=True)
        aux.write_comparison({V1: {condition: final[V1]}, TREATMENT: {condition: results}},
                             reference_hash, output=paired_output, control=V1, control_revision=V1_REVISION,
                             delta_label="v2_minus_v1")
    baseline.write_json(output / "signal_comparison.json", {
        "final": signal_report(final), "imvisible": signal_report(outside),
    })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = baseline.ROOT / "data"
    if not default.is_dir():
        default = baseline.ROOT.parent / "SparseCompletion_data"
    parser.add_argument("--data-root", type=Path, default=default)
    parser.add_argument("--profile", choices=(TREATMENT, "all"), default="all",
                        help="Select the reviewed three-class profile (default: all available profiles)")
    parser.add_argument("--condition", nargs="+", action="extend", type=str.lower,
                        choices=(*baseline.CONDITIONS, "all"), help="Select conditions (default: all four)")
    parser.add_argument("--verify", action="store_true", help="Verify data and controls without training")
    args = parser.parse_args()
    choices = set(args.condition or ("all",))
    if "all" in choices and len(choices) != 1:
        parser.error("Use --condition all on its own or list individual conditions")
    conditions = tuple(c for c in baseline.CONDITIONS if "all" in choices or c in choices)
    data_root = args.data_root.resolve()
    rows, coco, dataset = baseline.final_inputs(data_root)
    teacher_rows, _, reference, reference_hash, teacher_hash = aux.imported_results(
        rows, dataset, use_pseudo=any(c.startswith("pseudo/") for c in conditions))
    control, control_hash = controls(dataset, reference_hash)
    train_images, test_images, identity = external_inputs(data_root, rows)
    if args.verify:
        print(json.dumps(dict(dataset=dataset, external=identity, reference_sha256=reference_hash,
                              control_sha256={c: control_hash[c] for c in conditions}, seeds=baseline.SEEDS,
                              epochs=baseline.EPOCHS, precision="FP32", conditions=conditions,
                              profile=TREATMENT, new_runs=len(conditions) * len(baseline.SEEDS),
                              teacher_coverage_sha256=teacher_hash,
                              self_batch=baseline.BASE_CFG["batch_size"], external_per_class=EXTERNAL_PER_CLASS,
                              external_weight=EXTERNAL_WEIGHT, cuda_available=torch.cuda.is_available()),
                         indent=2))
        return
    if not torch.cuda.is_available():
        parser.error("CUDA is required for training")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "run.lock"), timeout=0):
        completed = {}
        for condition in baseline.CONDITIONS:
            folder = OUTPUT / condition.replace("/", "_")
            if not (folder / "signal_comparison.json").is_file():
                continue
            lock = baseline.read_json(folder / "selection_lock.json")
            protocol = baseline.read_json(folder / "protocol.json")
            if (lock["imported_reference_lock_sha256"] != reference_hash or protocol["dataset"] != dataset
                    or protocol["control_test_sha256"] != control_hash[condition] or protocol["external"] != identity):
                raise ValueError(f"Saved {condition} uses a different comparison protocol")
            completed[condition] = baseline.checked_test_results(folder, condition, lock)
        for condition in conditions:
            pseudo = condition.startswith("pseudo/")
            completed[condition] = run(condition, teacher_rows if pseudo else rows, coco, dataset,
                                       train_images, test_images, identity, reference, reference_hash,
                                       control[condition], control_hash[condition], teacher_hash if pseudo else None)
            aux.write_comparison({CONTROL: {c: control[c] for c in completed}, TREATMENT: completed},
                                 reference_hash, output=OUTPUT, control=CONTROL, control_revision=CONTROL_REVISION,
                                 delta_label="imvisible_minus_final_only")


if __name__ == "__main__":
    main()
