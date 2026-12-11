"""Evaluate a Green confidence rule on the fixed final validation and test splits."""

import json
from math import isfinite
from statistics import mean

import torch
from torch.utils.data import DataLoader

from dataset import CrossingDataset, LIGHT_MAP, collate_fn
from evaluate_v3 import signal_metrics
import final_baseline as baseline
from model import MultiTaskNet


GREEN = LIGHT_MAP["Green"]
RED = LIGHT_MAP["Red"]
NO_LIGHT = LIGHT_MAP["No-Light"]
PRECISION = "light_Green_precision"
RECALL = "light_Green_recall"


def summaries(validation):
    keys = [key for key in validation[0] if key.startswith("light_") and key != "light_cm"]
    return {key: mean(row[key] for row in validation) for key in (*keys, "red_as_green", "no_light_as_green")}


def metrics(truth, predictions):
    matrix = torch.bincount(3 * truth + predictions, minlength=9).reshape(3, 3)
    return {**signal_metrics(matrix), "red_as_green": int(matrix[RED, GREEN]),
            "no_light_as_green": int(matrix[NO_LIGHT, GREEN])}


def score_signals(logits, truth, threshold=None):
    predictions = logits.argmax(dim=1)
    if threshold is not None:
        reject = (predictions == GREEN) & (logits.softmax(dim=1)[:, GREEN] < threshold)
        fallback_indices = logits[:, [NO_LIGHT, RED]].argmax(dim=1)
        fallback = torch.where(fallback_indices == 0, NO_LIGHT, RED)
        predictions = torch.where(reject, fallback, predictions)
    return metrics(truth, predictions)


def select_threshold(validation, target_precision):
    """Maximize mean Green recall at the baseline precision using only validation."""
    thresholds = {0.0}
    for logits, _ in validation:
        green = logits.argmax(dim=1) == GREEN
        probabilities = logits.softmax(dim=1)[green, GREEN]
        # With a ">=" rule, use the first cutoff that changes a decision.
        cutoffs = torch.nextafter(probabilities, torch.full_like(probabilities, float("inf")))
        thresholds.update(cutoffs[cutoffs <= 1].tolist())
    best = None
    for threshold in sorted(thresholds):
        scores = [score_signals(logits, truth, threshold) for logits, truth in validation]
        precision = mean(row[PRECISION] for row in scores)
        if precision >= target_precision:
            rank = (mean(row[RECALL] for row in scores), precision, -threshold)
            if best is None or rank > best:
                best = rank
    return -best[2] if best is not None else None


def control_precision(folder, lock, expected_samples):
    scores = []
    for seed in baseline.SEEDS:
        chosen = lock["selected"][str(seed)]
        history = baseline.read_json(folder / f"seed_{seed}" / "validation.json")
        entry = next(row["validation"] for row in history if row["epoch"] == chosen["epoch"])
        if (any(entry[key] != value for key, value in chosen["validation"].items())
                or sum(map(sum, entry["light_cm"])) != expected_samples
                or not isfinite(entry[PRECISION])):
            raise ValueError(f"Invalid control validation record: {folder}, seed {seed}")
        scores.append(entry[PRECISION])
    return mean(scores)


@torch.inference_mode()
def predictions_for(loader, folder, lock, model, device):
    scores = []
    for seed in baseline.SEEDS:
        chosen = lock["selected"][str(seed)]
        state = torch.load(folder / chosen["evaluation_weights"], map_location=device, weights_only=True)
        model.load_state_dict(state)
        del state
        logits, labels = [], []
        for batch in loader:
            logits.append(model.forward_light(batch["image"].to(device)).cpu())
            labels.append(batch["light"])
        scores.append((torch.cat(logits), torch.cat(labels)))
    return scores


def evaluate_calibration(folder, csv_path, coco, condition, lock, original, options, target_precision):
    output = folder / "green_threshold_check.json"
    identity = {
        "source_sha256": baseline.digest(__file__),
        "selection_sha256": baseline.digest(folder / "selection_lock.json"),
        "test_sha256": baseline.digest(folder / "test_results.csv"),
        "validation_precision_target": target_precision,
    }
    if output.is_file() and baseline.read_json(output).get("identity") == identity:
        return
    device = baseline.BASE_CFG["device"]
    order = condition.split("/")[1]
    model = MultiTaskNet(pretrained=False, max_objects=baseline.BASE_CFG["max_objects"], **options).to(device).eval()

    def collect(split):
        dataset = CrossingDataset(csv_path, split, coco, max_objects=baseline.BASE_CFG["max_objects"], kpt_order=order)
        if len(dataset) != baseline.SPLIT_SIZES[split]:
            raise ValueError(f"Unexpected number of {split} samples")
        loader = DataLoader(dataset, batch_size=8, num_workers=2, collate_fn=collate_fn, persistent_workers=True)
        return predictions_for(loader, folder, lock, model, device)

    validation = collect("val")
    threshold = select_threshold(validation, target_precision)
    test = collect("test")
    report = {"identity": identity, "threshold": threshold, "target_met_on_validation": threshold is not None,
              "rule": "Keep argmax Green if softmax Green meets the threshold; otherwise use the stronger non-Green class.",
              "validation": {}, "test": {}}
    for split, scores in (("validation", validation), ("test", test)):
        for name, cutoff in (("argmax", None), ("threshold", threshold)):
            if name == "threshold" and threshold is None:
                continue
            results = [score_signals(logits, truth, cutoff) for logits, truth in scores]
            if split == "test" and name == "argmax":
                expected = [json.loads(row["light_cm"]) for row in original]
                if [row["light_cm"] for row in results] != expected:
                    raise ValueError(f"Signal-only argmax does not match saved test: {folder}")
            report[split][name] = {
                "mean": summaries(results),
                "per_seed": {str(seed): row for seed, row in zip(baseline.SEEDS, results)},
            }
    baseline.write_json(output, report)
