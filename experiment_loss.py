"""Optional, isolated training losses for the controlled main-only comparisons."""

import torch
import torch.nn.functional as F


def hard_negative_light_loss(logits, labels, *, fraction=0.25, weight=0.5):
    """Train-only online mining of false-Green-prone Red/No-Light samples.

    The ordinary three-class CE remains in the loss. Within each negative
    class, rank by predicted Green probability and add CE on the top fraction.
    Detached ranking prevents a discontinuous selection gradient.
    """
    if not (0 < fraction <= 1 and weight >= 0):
        raise ValueError("Invalid mining fraction or weight")
    if weight == 0:
        return logits.new_zeros(())
    scores = logits.detach().softmax(dim=1)[:, 1]
    terms = []
    for label in (0, 2):
        indices = torch.where(labels == label)[0]
        if indices.numel():
            count = max(1, int(torch.ceil(logits.new_tensor(indices.numel() * fraction)).item()))
            hard = indices[scores[indices].topk(count).indices]
            terms.append(F.cross_entropy(logits[hard], labels[hard]))
    return weight * torch.stack(terms).mean() if terms else logits.sum() * 0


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
    values = []
    samples = []
    for b in range(batch_size):
        for obj in range(true_points.shape[1]):
            if not bool((true_points[b, obj, 2:4, 2] > 0).all()):
                continue
            true_mid = true_points[b, obj, 2:4, :2].mean(dim=0)
            x = min(width - 1, max(0, round(float(true_mid[0] * (width - 1)))))
            y = min(height - 1, max(0, round(float(true_mid[1] * (height - 1)))))
            x0, x1 = max(0, x - patch_radius), min(width, x + patch_radius + 1)
            y0, y1 = max(0, y - patch_radius), min(height, y + patch_radius + 1)
            patch = sensor[b, 0, y0:y1, x0:x1]
            valid = (mask[b, 0, y0:y1, x0:x1] > 0.5) & torch.isfinite(patch) & (patch > 0)
            if not bool(valid.any()):
                continue
            predicted_mid = pred_points[b, obj, 2:4, :].mean(dim=0)
            grid = (predicted_mid * 2 - 1).view(1, 1, 1, 2)
            sample = F.grid_sample(pred_depth[b:b+1], grid, align_corners=False).reshape(())
            samples.append(sample)
            values.append(patch[valid].median().detach())
    if not samples:
        return pred_depth.sum() * 0
    return F.smooth_l1_loss(torch.stack(samples), torch.stack(values), beta=0.5)
