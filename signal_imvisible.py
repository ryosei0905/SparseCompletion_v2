"""Reviewed ImVisible signal-only batches, as used in the v2 signal experiment."""

from collections import Counter
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from dataset import IMG_SIZE, LIGHT_MAP
from color_processing import ColorSchedule, FIXED
from evaluate_v3 import signal_metrics
from final_baseline import digest, read_json


DATASET_ID = "reviewed_imvisible_2026-11-19_v1"
V1_PER_CLASS = 8
EXTERNAL_PER_CLASS = {"Red": 4, "Green": 4, "No-Light": 8}
EXTERNAL_WEIGHT = 0.5
TRAIN_COUNTS = {"Red": 853, "Green": 1332, "No-Light": 1468}
TEST_COUNTS = {"No-Light": 420, "Red": 244, "Green": 380}


class SignalImages(Dataset):
    def __init__(self, records, image_dir, color_schedule=None):
        self.records = records
        self.image_dir = image_dir
        self.color_schedule = color_schedule

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        record = self.records[i]
        with Image.open(self.image_dir / record["file"]) as source:
            image = np.asarray(source.convert("RGB"))
        if self.color_schedule is not None:
            image = self.color_schedule.apply(image, i)
        image = image.astype(np.float32) / 255.0
        return torch.from_numpy(image).permute(2, 0, 1), LIGHT_MAP[record["light"]]


def external_inputs(data_root, final_rows):
    manifest = data_root / "annotations/imvisible_reviewed/records.json"
    data = read_json(manifest)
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
            if digest(path) != record["file_sha256"]:
                raise ValueError(f"ImVisible file changed: {path}")
            with Image.open(path) as source:
                if source.size != IMG_SIZE[::-1]:
                    raise ValueError(f"ImVisible image must already match the model input size: {path}")
    identity = dict(dataset_id=DATASET_ID, manifest_sha256=digest(manifest),
                    eligible_train=TRAIN_COUNTS, test=TEST_COUNTS)
    return SignalImages(train, image_dir), SignalImages(test, image_dir), identity


class SignalBatchSampler:
    def __init__(self, dataset, steps, seed, *, version=2):
        self.steps = steps
        self.seed = seed
        self.version = version
        self.epoch = 0
        self.indices = {label: [i for i, row in enumerate(dataset.records) if row["light"] == label]
                        for label in TRAIN_COUNTS}

    def __iter__(self):
        rng = random.Random(self.seed * 1000 + self.epoch)
        no_light_rng = random.Random(f"{self.seed}:{self.epoch}:No-Light")
        for _ in range(self.steps):
            red = rng.sample(self.indices["Red"], V1_PER_CLASS)
            green = rng.sample(self.indices["Green"], V1_PER_CLASS)
            if self.version == 1:
                yield red + green
            else:
                # Retain half of V1's Red and Green draws at every update.
                no_light = no_light_rng.sample(self.indices["No-Light"], EXTERNAL_PER_CLASS["No-Light"])
                yield red[:EXTERNAL_PER_CLASS["Red"]] + green[:EXTERNAL_PER_CLASS["Green"]] + no_light

    def __len__(self):
        return self.steps


class ExternalSignalTraining:
    def __init__(self, dataset, steps, seed, *, num_workers=2, version=2):
        self.sampler = SignalBatchSampler(dataset, steps, seed, version=version)
        self.loader = DataLoader(dataset, batch_sampler=self.sampler, num_workers=num_workers,
                                 persistent_workers=num_workers > 0, generator=torch.Generator().manual_seed(seed))

    def batches(self, epoch):
        self.sampler.epoch = epoch
        if self.loader.dataset.color_schedule is not None:
            self.loader.dataset.color_schedule.epoch.fill_(epoch)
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


def with_color(external, profile, seed):
    """Apply fixed preprocessing to external train/test; random only to train."""
    train, test, identity = external
    if not profile:
        return external
    train = SignalImages(train.records, train.image_dir, ColorSchedule(profile, seed))
    test = SignalImages(test.records, test.image_dir,
                        ColorSchedule(profile, 0) if profile in FIXED else None)
    return train, test, identity


@torch.inference_mode()
def evaluate_signal(model, loader, device):
    matrix = torch.zeros((3, 3), dtype=torch.long)
    for images, truth in loader:
        predicted = model.forward_light(images.to(device)).argmax(dim=1).cpu()
        matrix += torch.bincount(3 * truth + predicted, minlength=9).reshape(3, 3)
    return signal_metrics(matrix)
