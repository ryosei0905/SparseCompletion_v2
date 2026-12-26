"""Train-only pedestrian-signal boxes; never infer boxes from image labels."""

import csv
from pathlib import Path

import torch
import torch.nn.functional as F


FIELDNAMES = ("frame_id", "light", "img_path", "x", "y", "w", "h", "approved")


def write_template(rows, path):
    """Create an annotation worksheet from Red/Green training images only."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to replace existing annotation worksheet: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    chosen = [row for row in rows if row["split"] == "train" and row["light"] in ("Red", "Green")]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows({"frame_id": row["frame_id"], "light": row["light"],
                          "img_path": row["img_path"], "x": "", "y": "", "w": "", "h": "",
                          "approved": ""} for row in chosen)
    return len(chosen)


def load_labels(path, rows):
    allowed = {row["frame_id"]: row for row in rows if row["split"] == "train"
               and row["light"] in ("Red", "Green")}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        labeled = list(csv.DictReader(stream))
    if not labeled or not set(FIELDNAMES).issubset(labeled[0]):
        raise ValueError("Signal boxes require the template columns")
    boxes = {}
    counts = {"Red": 0, "Green": 0}
    for row in labeled:
        if row["approved"].strip() != "1":
            continue
        frame_id = row["frame_id"]
        if frame_id in boxes or frame_id not in allowed:
            raise ValueError(f"Duplicate or non-training signal box: {frame_id}")
        if row["light"] != allowed[frame_id]["light"]:
            raise ValueError(f"Signal label mismatch: {frame_id}")
        if Path(row["img_path"]).resolve() != Path(allowed[frame_id]["img_path"]).resolve():
            raise ValueError(f"Signal image mismatch: {frame_id}")
        coords = [float(row[key]) for key in ("x", "y", "w", "h")]
        if any(not 0 <= value <= 1 for value in coords) or coords[2] <= 0 or coords[3] <= 0:
            raise ValueError(f"Invalid normalized signal box: {frame_id}")
        if coords[0] - coords[2] / 2 < 0 or coords[0] + coords[2] / 2 > 1:
            raise ValueError(f"Signal box extends beyond image: {frame_id}")
        if coords[1] - coords[3] / 2 < 0 or coords[1] + coords[3] / 2 > 1:
            raise ValueError(f"Signal box extends beyond image: {frame_id}")
        boxes[frame_id] = coords
        counts[row["light"]] += 1
    if not all(counts.values()):
        raise ValueError("At least one reviewed Red and Green training box is required")
    return boxes, counts


def location_loss(predicted_boxes, frame_ids, labels):
    indices = [index for index, frame_id in enumerate(frame_ids) if frame_id in labels]
    if not indices:
        return predicted_boxes.sum() * 0
    targets = predicted_boxes.new_tensor([labels[frame_ids[index]] for index in indices])
    return F.smooth_l1_loss(predicted_boxes[indices], targets, beta=0.1)
