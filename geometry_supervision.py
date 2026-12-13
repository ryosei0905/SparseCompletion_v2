"""Training targets derived from the retained four named keypoints."""

import torch
from torch.nn import functional as F

from dataset import IMG_SIZE


def to_raw_order(points, raw_order):
    return points.gather(-2, raw_order.unsqueeze(-1).expand_as(points))


def midpoints(points):
    """Return end-mid and start-mid, in the same coordinate system as the four points."""
    return torch.stack((points[..., :2, :].mean(-2), points[..., 2:, :].mean(-2)), dim=-2)


def doubled_direction(line, minimum_length):
    x, y = F.normalize(line, dim=-1, eps=minimum_length).unbind(-1)
    return torch.stack((x.square() - y.square(), 2.0 * x * y), dim=-1)


def geometry_losses(predicted, targets, object_mask, weights, *, angle_vector=None, midpoint_output=False):
    """Supervise the four points and the optional independent direction."""
    valid = (object_mask > 0.5) & (targets[..., 2] > 0.5).all(-1)
    valid &= torch.isfinite(targets[..., :2]).all(dim=(-1, -2))
    pred_mid = predicted[valid] if midpoint_output else midpoints(predicted[valid])
    gt_mid = midpoints(targets[valid][..., :2])
    losses = {}
    if "midpoint" in weights:
        losses["midpoint"] = (pred_mid - gt_mid).abs().sum() / max(pred_mid.numel(), 1)
    if "angle" in weights or "direct_angle" in weights:
        height, width = IMG_SIZE
        scale = pred_mid.new_tensor((width, -height))
        gt_line = (gt_mid[:, 1] - gt_mid[:, 0]) * scale
        defined = gt_line.norm(dim=-1) > 1e-6
        gt_direction = doubled_direction(gt_line[defined], minimum_length=1e-6)
        directions = {}
        if "angle" in weights:
            pred_line = (pred_mid[:, 1] - pred_mid[:, 0]) * scale
            # Stabilize gradients when the predicted midpoints nearly coincide.
            directions["angle"] = doubled_direction(pred_line[defined], minimum_length=1.0)
        if "direct_angle" in weights:
            directions["direct_angle"] = F.normalize(angle_vector[valid][defined], dim=-1, eps=0.01)
        for name, direction in directions.items():
            error = 1.0 - (direction * gt_direction).sum(-1).clamp(-1.0, 1.0)
            losses[name] = error.sum() / max(error.numel(), 1)
    return losses
