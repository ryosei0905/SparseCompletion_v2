"""Signal-only pretraining on the reviewed ImVisible TRAIN split."""

from collections import Counter
from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from dataset import LIGHT_MAP, IMG_SIZE
from model import MultiTaskNet
import final_baseline as baseline

DATASET_ID = "reviewed_imvisible_2026-11-19_v1"
COUNTS = {"Red": 853, "Green": 1332, "No-Light": 1468}
EPOCHS = 15


class SignalImages(Dataset):
    def __init__(self, records, folder):
        self.records, self.folder = records, folder

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.folder / record["file"]) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(image.copy()).permute(2, 0, 1), LIGHT_MAP[record["light"]]


def training_inputs(data_root, final_rows):
    manifest = data_root / "annotations/imvisible_reviewed/records.json"
    data = baseline.read_json(manifest)
    if data["dataset_id"] != DATASET_ID:
        raise ValueError("Unexpected reviewed ImVisible dataset")
    folder = data_root / "shared_data" / DATASET_ID / "images"
    own_pixels = {row["pixel_sha256"] for row in final_rows}
    sessions, pixels, files, train = {}, {}, set(), []
    for record in data["records"]:
        name, split, key = record["file"], record["split"], record["pixel_sha256"]
        if (Path(name).name != name or name in files or key in own_pixels
                or sessions.setdefault(record["session"], split) != split
                or pixels.setdefault(key, split) != split):
            raise ValueError(f"ImVisible duplication or split leakage: {name}")
        files.add(name)
        if split != "train":
            continue
        path = folder / name
        if baseline.digest(path) != record["file_sha256"]:
            raise ValueError(f"Changed ImVisible image: {name}")
        with Image.open(path) as source:
            if source.size != IMG_SIZE[::-1]:
                raise ValueError(f"Incorrect image dimensions: {name}")
        train.append(record)
    if Counter(r["light"] for r in train) != COUNTS:
        raise ValueError("Unexpected ImVisible training counts")
    identity = {"dataset_id": DATASET_ID, "manifest_sha256": baseline.digest(manifest),
                "train_counts": COUNTS, "pretrain_epochs": EPOCHS}
    return SignalImages(train, folder), identity


def pretrain(seed, dataset, identity, output):
    """Fixed-length signal pretraining. Never reads final validation or test."""
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / f"signal_pretrain_seed_{seed}.pt"
    metadata = output / f"signal_pretrain_seed_{seed}.json"
    expected = {**identity, "seed": seed, "source_sha256": baseline.digest(__file__)}
    if checkpoint.exists() or metadata.exists():
        if not checkpoint.exists() or not metadata.exists() or baseline.read_json(metadata) != {
                **expected, "checkpoint_sha256": baseline.digest(checkpoint)}:
            raise RuntimeError("Existing signal pretraining artifact does not match")
        return checkpoint
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MultiTaskNet(pretrained=True, predict_bbox=False, predict_height=False).cuda()
    params = (list(model.encoder.parameters()) + list(model.head_feat.parameters())
              + list(model.light_head.parameters()))
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4,
                        generator=generator, drop_last=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=3e-3, epochs=EPOCHS, steps_per_epoch=len(loader), pct_start=0.3)
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for images, labels in loader:
            images, labels = images.cuda(non_blocking=True), labels.cuda(non_blocking=True)
            features = model.encoder(images)[-1]
            logits = model.light_head(model.head_feat(model.gap(features).flatten(1)))
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())
        print(f"ImVisible pretrain seed {seed} epoch {epoch + 1}/{EPOCHS} CE {total / len(loader):.4f}", flush=True)
    state = model.state_dict()
    transfer = {key: value.cpu() for key, value in state.items()
                if key.startswith(("encoder.", "head_feat.", "light_head."))}
    baseline.save(checkpoint, transfer)
    baseline.write_json(metadata, {**expected, "checkpoint_sha256": baseline.digest(checkpoint)})
    return checkpoint
