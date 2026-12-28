"""Reviewed ImVisible training batches for signal-only auxiliary supervision."""
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from dataset import LIGHT_MAP
from model import MultiTaskNet


class ExternalImages(Dataset):
    def __init__(self, records, folder):
        self.records, self.folder = records, folder

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        with Image.open(self.folder / row["file"]) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255
        return torch.from_numpy(image.copy()).permute(2, 0, 1), LIGHT_MAP[row["light"]]


class SignalBatch:
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, seed
        self.by_class = {name: [i for i, row in enumerate(dataset.records)
                                if row["light"] == name]
                         for name in ("No-Light", "Red", "Green")}

    def batches(self, epoch, steps):
        rng = random.Random(self.seed * 1000 + epoch)
        for _ in range(steps):
            indices = [i for name, count in (("No-Light", 8), ("Red", 4), ("Green", 4))
                       for i in rng.sample(self.by_class[name], count)]
            images, labels = zip(*(self.dataset[i] for i in indices))
            yield torch.stack(images), torch.tensor(labels)


@torch.inference_mode()
def evaluate_external(data_root, output, model_options, seeds):
    """Reserved ImVisible test split; never used for fitting or selection."""
    import final_baseline as baseline

    manifest = baseline.read_json(data_root / "annotations/imvisible_reviewed/records.json")
    folder = data_root / "shared_data" / manifest["dataset_id"] / "images"
    records = [row for row in manifest["records"] if row["split"] == "test"]
    for row in records:
        if baseline.digest(folder / row["file"]) != row["file_sha256"]:
            raise ValueError("Changed external test image: " + row["file"])
    loader = DataLoader(ExternalImages(records, folder), batch_size=16, num_workers=2)
    lock = baseline.read_json(output / "selection_lock.json")
    result = []
    for seed in seeds:
        model = MultiTaskNet(pretrained=False, **model_options).cuda().eval()
        entry = lock["selected"][str(seed)]
        model.load_state_dict(torch.load(output / entry["evaluation_weights"],
                                         map_location="cuda", weights_only=True))
        confusion = torch.zeros((3, 3), dtype=torch.long)
        for images, labels in loader:
            prediction = model(images.cuda(non_blocking=True))["light"].argmax(1).cpu()
            confusion += torch.bincount(3 * labels + prediction, minlength=9).reshape(3, 3)
        matrix = confusion.tolist()
        metrics = {}
        for index, name in enumerate(("No-Light", "Green", "Red")):
            tp = confusion[index, index].item()
            precision = tp / max(1, confusion[:, index].sum().item())
            recall = tp / max(1, confusion[index, :].sum().item())
            metrics[name] = {"precision": precision, "recall": recall,
                             "f1": 2 * precision * recall / max(1e-12, precision + recall)}
        result.append({"seed": seed, "epoch": entry["epoch"],
                       "counts": {name: int(confusion[index].sum())
                                  for index, name in enumerate(("No-Light", "Green", "Red"))},
                       "confusion": matrix, "metrics": metrics})
    baseline.write_json(output / "external_test_summary.json", result)
    return result
