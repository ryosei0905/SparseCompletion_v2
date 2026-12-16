"""Named entrance distance targets and paired scalar/dense evaluation."""
import torch
from torch.nn import functional as F


RADIUS = 4
MIN_PIXELS = 10
MIN_SENSOR_M = 0.5
MAX_SENSOR_M = 20.0
NEAR_M = (2.0, 5.0)
METRICS = ("point_angle_mae_deg", "entrance_2-5m_RMSE_m", "light_macro_f1")


def raw_entrance_center(batch):
    return batch.get("raw_keypoints", batch["keypoints"])[..., 2:, :2].mean(dim=-2)


def patch_median(depth, centers, *, valid=None, minimum=1, sensor=False):
    """Median of the in-frame window, with NaN for unsupported locations."""
    height, width = depth.shape[-2:]
    xy = centers * centers.new_tensor((width, height))
    present = torch.isfinite(xy).all(-1) & (centers >= 0).all(-1) & (centers < 1).all(-1)
    x, y = (xy.nan_to_num().clamp(min=0) + 0.5).long().unbind(-1)
    offsets = torch.arange(-RADIUS, RADIUS + 1, device=depth.device)
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    xx = x.clamp(max=width - 1).unsqueeze(-1) + dx.flatten()
    yy = y.clamp(max=height - 1).unsqueeze(-1) + dy.flatten()
    inside = present.unsqueeze(-1) & (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    image = torch.arange(depth.shape[0], device=depth.device)[:, None, None]
    indices = image, 0, yy.clamp(0, height - 1), xx.clamp(0, width - 1)
    patch = depth[indices]
    keep = inside & torch.isfinite(patch) & (patch > 0)
    if sensor:
        keep &= (patch >= MIN_SENSOR_M) & (patch < MAX_SENSOR_M)
    if valid is not None:
        keep &= valid[indices] > 0.5
    count = keep.sum(-1, keepdim=True)
    ordered = patch.masked_fill(~keep, float("inf")).sort(-1).values
    lo = ordered.gather(-1, (count - 1).clamp_min(0) // 2)
    hi = ordered.gather(-1, count // 2)
    value = ((lo + hi) * 0.5).squeeze(-1)
    return value.masked_fill(count.squeeze(-1) < minimum, float("nan"))


def entrance_target(batch, *, use_teacher=False):
    target_points = batch.get("raw_keypoints", batch["keypoints"])
    annotated = (batch["obj_mask"] > 0.5) & (target_points[..., 2] > 0.5).all(-1)
    if use_teacher:
        annotated &= batch["has_teacher"] > 0.5
    values = patch_median(batch["teacher" if use_teacher else "depth"], raw_entrance_center(batch),
                          valid=None if use_teacher else batch["depth_mask"], minimum=MIN_PIXELS, sensor=True)
    return values.masked_fill(~annotated, float("nan"))


def distance_loss(estimate, batch, *, use_teacher, near_range=None):
    truth = entrance_target(batch, use_teacher=use_teacher)
    valid = torch.isfinite(truth)
    target = truth[valid]
    losses = F.smooth_l1_loss(estimate[valid], target, beta=0.5, reduction="none")
    if near_range is None:
        return losses.sum() / valid.sum().clamp_min(1)
    low, high, weight = near_range
    weights = torch.where((target >= low) & (target < high), weight, 1.0)
    return (losses * weights).sum() / weights.sum().clamp_min(1)


class EntranceMetrics:
    """Compare distance predictions in annotated slots on one set of sensor targets."""

    def __init__(self):
        self.errors = {"all": [], "2-5m": []}
        self.eligible = {"all": 0, "2-5m": 0}

    def add(self, out, batch):
        truth = entrance_target(batch)
        if "entrance_distance" in out:
            prediction = out["entrance_distance"]
        else:
            centers = out["keypoints_reg"][..., 2:, :].mean(dim=-2)
            prediction = patch_median(out["depth"], centers)
        eligible = torch.isfinite(truth)
        for label, subset in (("all", eligible), ("2-5m", eligible & (truth >= NEAR_M[0]) & (truth < NEAR_M[1]))):
            self.eligible[label] += int(subset.sum().item())
            valid = subset & torch.isfinite(prediction) & (prediction > 0)
            self.errors[label].append((prediction[valid] - truth[valid]).abs().cpu())

    def summary(self):
        result = {}
        for label, batches in self.errors.items():
            errors = torch.cat(batches) if batches else torch.empty(0)
            prefix = f"entrance_{label}"
            result.update({f"{prefix}_eligible": self.eligible[label], f"{prefix}_count": errors.numel(),
                           f"{prefix}_MAE_m": errors.mean().item() if errors.numel() else None,
                           f"{prefix}_RMSE_m": errors.square().mean().sqrt().item() if errors.numel() else None,
                           f"{prefix}_P90_m": errors.quantile(0.9).item() if errors.numel() else None})
        return result
