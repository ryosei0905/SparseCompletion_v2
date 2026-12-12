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


def visible_crossings(targets, object_mask):
    return ((object_mask > 0.5) & (targets[..., 2] > 0.5).all(-1)
            & torch.isfinite(targets[..., :2]).all(dim=(-1, -2)))


def pixel_direction(points):
    height, width = IMG_SIZE
    return (points[:, 1] - points[:, 0]) * points.new_tensor((width, -height))


def direction_loss(prediction, target):
    error = 1.0 - (prediction * target).sum(-1).clamp(-1.0, 1.0)
    return error.sum() / max(error.numel(), 1)


def midpoint_direction_loss(pred_mid, target_mid):
    gt_line = pixel_direction(target_mid)
    defined = gt_line.norm(dim=-1) > 1e-6
    predicted = doubled_direction(pixel_direction(pred_mid)[defined], minimum_length=1.0)
    target = doubled_direction(gt_line[defined], minimum_length=1e-6)
    return direction_loss(predicted, target)


def geometry_losses(predicted, targets, object_mask, weights):
    """Apply auxiliary geometry losses to a four-point output."""
    valid = visible_crossings(targets, object_mask)
    pred_mid = midpoints(predicted[valid])
    gt_mid = midpoints(targets[valid][..., :2])
    losses = {}
    if "midpoint" in weights:
        losses["midpoint"] = (pred_mid - gt_mid).abs().sum() / max(pred_mid.numel(), 1)
    for key in ("angle", "point_angle"):
        if key in weights:
            losses[key] = midpoint_direction_loss(pred_mid, gt_mid)
    return losses


def native_geometry_losses(outputs, targets, object_mask, weights=()):
    """Supervise independent midpoint coordinates and/or a doubled-angle vector."""
    valid = visible_crossings(targets, object_mask)
    target_mid = midpoints(targets[valid][..., :2])
    losses = {}
    if "midpoints_reg" in outputs:
        pred_mid = outputs["midpoints_reg"][valid]
        error = (pred_mid - target_mid).abs()
        losses["midpoint"] = error.sum() / max(error.numel(), 1)
        if "point_angle" in weights:
            losses["point_angle"] = midpoint_direction_loss(pred_mid, target_mid)
    if "angle_vector" in outputs:
        line = pixel_direction(target_mid)
        defined = line.norm(dim=-1) > 1e-6
        target = doubled_direction(line[defined], minimum_length=1e-6)
        predicted = F.normalize(outputs["angle_vector"][valid][defined], dim=-1, eps=0.01)
        key = "direct_angle" if "direct_angle" in weights else "angle"
        losses[key] = direction_loss(predicted, target)
    return losses
