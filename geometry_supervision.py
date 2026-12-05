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


def geometry_losses(predicted, targets, object_mask, weights):
    """Use complete visible pairs, with no additional model outputs."""
    valid = (object_mask > 0.5) & (targets[..., 2] > 0.5).all(-1)
    valid &= torch.isfinite(targets[..., :2]).all(dim=(-1, -2))
    pred_mid = midpoints(predicted[valid])
    gt_mid = midpoints(targets[valid][..., :2])
    losses = {}
    if "midpoint" in weights:
        losses["midpoint"] = (pred_mid - gt_mid).abs().sum() / max(pred_mid.numel(), 1)
    if "angle" in weights:
        height, width = IMG_SIZE
        scale = pred_mid.new_tensor((width, -height))
        pred_line = (pred_mid[:, 1] - pred_mid[:, 0]) * scale
        gt_line = (gt_mid[:, 1] - gt_mid[:, 0]) * scale
        defined = gt_line.norm(dim=-1) > 1e-6
        # Stabilize gradients when the predicted midpoints nearly coincide.
        pred_direction = doubled_direction(pred_line[defined], minimum_length=1.0)
        gt_direction = doubled_direction(gt_line[defined], minimum_length=1e-6)
        error = 1.0 - (pred_direction * gt_direction).sum(-1).clamp(-1.0, 1.0)
        losses["angle"] = error.sum() / max(error.numel(), 1)
    return losses


def native_geometry_losses(outputs, targets, object_mask):
    """Supervise independent midpoint coordinates and/or a doubled-angle vector."""
    valid = (object_mask > 0.5) & (targets[..., 2] > 0.5).all(-1)
    valid &= torch.isfinite(targets[..., :2]).all(dim=(-1, -2))
    target_mid = midpoints(targets[valid][..., :2])
    losses = {}
    if "midpoints_reg" in outputs:
        error = (outputs["midpoints_reg"][valid] - target_mid).abs()
        losses["midpoint"] = error.sum() / max(error.numel(), 1)
    if "angle_vector" in outputs:
        height, width = IMG_SIZE
        line = (target_mid[:, 1] - target_mid[:, 0]) * target_mid.new_tensor((width, -height))
        defined = line.norm(dim=-1) > 1e-6
        target = doubled_direction(line[defined], minimum_length=1e-6)
        predicted = F.normalize(outputs["angle_vector"][valid][defined], dim=-1, eps=0.01)
        error = 1.0 - (predicted * target).sum(-1).clamp(-1.0, 1.0)
        losses["angle"] = error.sum() / max(error.numel(), 1)
    return losses
