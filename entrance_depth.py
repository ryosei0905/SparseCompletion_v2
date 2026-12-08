"""Local depth supervision and distance diagnostics at the named entrance midpoint."""

from math import floor

import numpy as np
import torch
from torch.nn import functional as F


def masked_median(values, valid):
    """Median along each patch, averaging the middle pair for an even count."""
    count = valid.sum(dim=-1, keepdim=True)
    sorted_values = values.masked_fill(~valid, float("inf")).sort(dim=-1).values
    lower = sorted_values.gather(-1, (count - 1).clamp_min(0) // 2)
    upper = sorted_values.gather(-1, count // 2)
    return ((lower + upper) * 0.5).squeeze(-1)


def entrance_depth_loss(predicted_depth, batch, *, use_teacher, radius, min_pixels, beta):
    """Supervise the local depth median without updating the keypoint predictions."""
    targets = batch.get("raw_keypoints", batch["keypoints"])
    height, width = predicted_depth.shape[-2:]
    center = targets[..., 2:, :2].mean(dim=-2) * targets.new_tensor((width, height))
    x, y = center.unbind(-1)
    eligible = (batch["obj_mask"] > 0.5) & (targets[..., 2] > 0.5).all(dim=-1)
    eligible &= (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if use_teacher:
        eligible &= batch["has_teacher"].reshape(-1, 1) > 0.5
    image, slot = eligible.nonzero(as_tuple=True)
    if image.numel() == 0:
        return predicted_depth[..., :0].sum()

    x = (x[image, slot] + 0.5).long().clamp(max=width - 1)
    y = (y[image, slot] + 0.5).long().clamp(max=height - 1)
    offsets = torch.arange(-radius, radius + 1, device=x.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    xx = x[:, None] + dx.flatten()
    yy = y[:, None] + dy.flatten()
    inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    index = (image[:, None], 0, yy.clamp(0, height - 1), xx.clamp(0, width - 1))
    depth = batch["teacher" if use_teacher else "depth"][index]
    valid = inside & (depth >= 0.5) & (depth < 20.0)
    if not use_teacher:
        valid &= batch["depth_mask"][index] > 0.5
    truth = masked_median(depth, valid)
    near = (valid.sum(dim=-1) >= min_pixels) & (truth >= 2.0) & (truth < 5.0)
    # Use the full clipped prediction patch, as in the app's depth readout.
    estimate = masked_median(predicted_depth[index], inside)
    return F.smooth_l1_loss(estimate[near], truth[near], beta=beta, reduction="sum") / near.sum().clamp_min(1)


def patch_median(depth, point, valid=None, radius=4):
    height, width = depth.shape
    x, y = point
    if not (0 <= x < width and 0 <= y < height):
        return None
    x = min(floor(x + 0.5), width - 1)
    y = min(floor(y + 0.5), height - 1)
    area = (
        slice(max(0, y - radius), min(height, y + radius + 1)),
        slice(max(0, x - radius), min(width, x + radius + 1)),
    )
    patch = depth[area]
    keep = np.isfinite(patch) & (patch > 0)
    if valid is not None:
        keep &= valid[area] > 0.5
    return float(np.median(patch[keep])) if keep.any() else None


class EntranceDepthMetrics:
    def __init__(self):
        self.visible_count = 0
        self.sensor_count = 0
        self.near_count = 0
        self.errors = {"gt_position": [], "predicted_position": []}

    def add(self, predictions, targets, predicted_depth, sensor_depth, sensor_mask, selected, *, raw_order=None):
        slots = selected.nonzero(as_tuple=False).cpu().tolist()
        if not slots:
            return
        if raw_order is not None:
            predictions = predictions.gather(-2, raw_order.unsqueeze(-1).expand_as(predictions))
        dimensions = (predicted_depth.shape[-1], predicted_depth.shape[-2])
        predicted_midpoints = predictions[..., 2:, :2].mean(-2).cpu().numpy() * dimensions
        gt_midpoints = targets[..., 2:, :2].mean(-2).cpu().numpy() * dimensions
        depth_maps = predicted_depth[:, 0].cpu().numpy()
        sensor = sensor_depth[:, 0].cpu().numpy()
        mask = sensor_mask[:, 0].cpu().numpy()
        for image, slot in slots:
            self.visible_count += 1
            gt_midpoint = gt_midpoints[image, slot]
            # Match the lower sensor bound used by the standard depth evaluation.
            sensor_valid = (mask[image] > 0.5) & (sensor[image] >= 0.5)
            target = patch_median(sensor[image], gt_midpoint, sensor_valid)
            if target is None:
                continue
            self.sensor_count += 1
            if not 2.0 <= target < 5.0:
                continue
            self.near_count += 1
            for name, point in (("gt_position", gt_midpoint),
                                ("predicted_position", predicted_midpoints[image, slot])):
                value = patch_median(depth_maps[image], point)
                if value is not None:
                    self.errors[name].append(abs(value - target))

    def summary(self):
        result = {
            "entrance_visible_count": self.visible_count,
            "entrance_sensor_count": self.sensor_count,
            "entrance_2-5m_count": self.near_count,
        }
        for name, errors in self.errors.items():
            prefix = f"entrance_2-5m_{name}"
            result[f"{prefix}_count"] = len(errors)
            result[f"{prefix}_mae_m"] = float(np.mean(errors)) if errors else None
            result[f"{prefix}_p90_m"] = float(np.percentile(errors, 90)) if errors else None
        return result
