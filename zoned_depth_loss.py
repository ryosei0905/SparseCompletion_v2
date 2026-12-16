"""V19's sensor-depth RMSE balanced by image and by occupied distance band."""
import torch


DEPTH_BANDS = ((0.5, 5.0), (5.0, 10.0), (10.0, 20.0))
RMSE_EPSILON_M = 0.001


def zoned_rmse_loss(predicted, target, mask):
    valid = (mask > 0.5) & torch.isfinite(target)
    predicted = predicted.float()
    image_sums = predicted.new_zeros(predicted.shape[0])
    occupied_bands = torch.zeros_like(image_sums)
    for low, high in DEPTH_BANDS:
        in_band = valid & (target >= low) & (target < high)
        pixels = in_band.flatten(1).sum(1)
        # Mask before subtraction so invalid targets cannot introduce NaNs.
        errors = predicted.masked_fill(~in_band, 0) - target.masked_fill(~in_band, 0)
        mse = errors.square().flatten(1).sum(1) / pixels.clamp_min(1)
        smoothed_rmse = (mse + RMSE_EPSILON_M ** 2).sqrt() - RMSE_EPSILON_M
        image_sums = image_sums + smoothed_rmse * (pixels > 0)
        occupied_bands = occupied_bands + (pixels > 0)
    per_image = image_sums / occupied_bands.clamp_min(1)
    with_depth = occupied_bands > 0
    return per_image.masked_select(with_depth).sum() / with_depth.sum().clamp_min(1)


def zoned_rmse_for_batch(predicted, batch, *, use_teacher):
    if use_teacher:
        teacher_present = batch["has_teacher"].reshape(-1, 1, 1, 1) > 0.5
        return zoned_rmse_loss(predicted, batch["teacher"], teacher_present)
    return zoned_rmse_loss(predicted, batch["depth"], batch["depth_mask"])
