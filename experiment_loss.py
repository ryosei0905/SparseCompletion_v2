"""Optional, isolated training losses for the controlled main-only comparisons."""

import torch
import torch.nn.functional as F


def unsafe_green_penalty(logits, labels, strength):
    """Penalize Green probability when the truth is Red or No-Light.

    LIGHT_MAP: No-Light=0, Green=1, Red=2. The class-mean reduction prevents
    the large No-Light class from drowning out Red mistakes.
    """
    if strength <= 0:
        return logits.new_zeros(())
    probability = logits.softmax(dim=1)[:, 1].clamp(max=1 - 1e-6)
    terms = []
    for label in (0, 2):
        active = labels == label
        if active.any():
            terms.append(-torch.log1p(-probability[active]).mean())
    return strength * torch.stack(terms).mean() if terms else logits.new_zeros(())


def entrance_weighted_keypoint_loss(pred, target, near_weight):
    """Same normalized L1 as the baseline, reweighting near points 2/3.

    Dividing by the mean point weight keeps the overall loss scale comparable.
    """
    visible = target[..., 2:3]
    weights = pred.new_tensor([1, 1, near_weight, near_weight]).view(1, 1, 4, 1)
    weighted = visible * weights
    return ((pred - target[..., :2]).abs() * weighted).sum() / weighted.sum().clamp(min=1) / 2


def predicted_entrance_depth_loss(pred_depth, pred_points, true_points, sensor, mask,
                                  *, patch_radius=4):
    """Supervise the depth sampled at the predicted near-side midpoint.

    The sensor target is the median of valid values near the annotated midpoint;
    the predicted midpoint is kept differentiable for both depth and coordinates.
    Only objects with both near-side points and a valid sensor patch contribute.
    """
    batch_size, _, height, width = sensor.shape
    objects = true_points.shape[1]
    true_mid = true_points[:, :, 2:4, :2].mean(dim=2)
    predicted_mid = pred_points[:, :, 2:4, :].mean(dim=2)
    diameter = 2 * patch_radius + 1
    yy, xx = torch.meshgrid(torch.arange(-patch_radius, patch_radius + 1,
                                          device=sensor.device),
                            torch.arange(-patch_radius, patch_radius + 1,
                                          device=sensor.device), indexing="ij")
    offsets = torch.stack((xx * (2 / width), yy * (2 / height)), dim=-1)
    grid = (true_mid * 2 - 1)[:, :, None, None, :] + offsets
    grid = grid.reshape(batch_size, objects * diameter, diameter, 2)
    sensor_patches = F.grid_sample(sensor, grid, mode="nearest", padding_mode="border",
                                   align_corners=False).reshape(batch_size, objects, -1)
    mask_patches = F.grid_sample(mask, grid, mode="nearest", padding_mode="border",
                                 align_corners=False).reshape(batch_size, objects, -1)
    # The historical dataset clamps missing zeroes to 0.001 m before forming
    # depth_mask. Exclude those values here without altering the main-only loss.
    valid = ((mask_patches > .5) & torch.isfinite(sensor_patches)
             & (sensor_patches > .001001) & (sensor_patches < 20))
    count = valid.sum(dim=-1)
    sorted_values = torch.where(valid, sensor_patches, torch.inf).sort(dim=-1).values
    median_index = ((count - 1).clamp(min=0) // 2).unsqueeze(-1)
    target = sorted_values.gather(-1, median_index).squeeze(-1).detach()
    pred_grid = (predicted_mid * 2 - 1).unsqueeze(2)
    sampled = F.grid_sample(pred_depth, pred_grid, align_corners=False).squeeze(1).squeeze(-1)
    visible = (true_points[:, :, 2:4, 2] > 0).all(dim=-1)
    included = (count > 0) & visible
    if not included.any():
        return pred_depth.sum() * 0
    return F.smooth_l1_loss(sampled[included], target[included], beta=0.5)
