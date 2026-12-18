"""Compare predicted and sensor depth over the annotated entrance patch."""

from math import floor

import numpy as np


ENTRANCE_METRICS = (
    "entrance_2-5m_gt_position_mae_m",
    "entrance_2-5m_gt_position_p90_m",
    "entrance_2-5m_predicted_position_mae_m",
    "entrance_2-5m_predicted_position_p90_m",
)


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
        keep &= valid[area]
    return float(np.median(patch[keep])) if keep.any() else None


class EntranceDepthMetrics:
    def __init__(self):
        self.target_count = 0
        self.errors = {"gt_position": [], "predicted_position": []}

    def add(self, predictions, raw_points, estimated, sensor, mask, selected, *, raw_order=None):
        slots = selected.nonzero(as_tuple=False).cpu().tolist()
        height, width = estimated.shape[-2:]
        if raw_order is not None:
            predictions = predictions.gather(-2, raw_order.unsqueeze(-1).expand_as(predictions))
        # Points 2 and 3 in the raw annotation describe the near edge.
        midpoints = raw_points[..., 2:, :2].mean(-2).cpu().numpy() * (width, height)
        predicted_midpoints = predictions[..., 2:, :2].mean(-2).cpu().numpy() * (width, height)
        estimated, sensor, mask = (x[:, 0].cpu().numpy() for x in (estimated, sensor, mask))
        for image, slot in slots:
            point = midpoints[image, slot]
            valid = (mask[image] > 0.5) & (sensor[image] >= 0.5)
            target = patch_median(sensor[image], point, valid)
            if target is None or not 2.0 <= target < 5.0:
                continue
            self.target_count += 1
            for name, center in (("gt_position", point), ("predicted_position", predicted_midpoints[image, slot])):
                prediction = patch_median(estimated[image], center)
                if prediction is not None:
                    self.errors[name].append(abs(prediction - target))

    def summary(self):
        result = {"entrance_2-5m_count": self.target_count}
        for position, errors in self.errors.items():
            key = f"entrance_2-5m_{position}"
            result[f"{key}_count"] = len(errors)
            result[f"{key}_mae_m"] = float(np.mean(errors)) if errors else None
            result[f"{key}_p90_m"] = float(np.percentile(errors, 90)) if errors else None
        return result
