"""RGB-preserving color experiments at the model's 256 x 512 input size."""

import random

import cv2
import numpy as np
import torch


FIXED = ("saturation", "clahe", "color-difference", "gamma")
RANDOM = ("exposure-saturation", "white-balance")
PROFILES = (*FIXED, *RANDOM)


def apply_color(image, profile, *, seed=0, epoch=0, index=0):
    """Return uint8 RGB. Random profiles apply on train only."""
    if profile is None:
        return image
    if profile not in PROFILES:
        raise ValueError(profile)
    x = image.astype(np.float32) / 255.0
    if profile == "clahe":
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if profile in RANDOM:
        rng = random.Random(f"{seed}:{epoch}:{index}:{profile}")
        if profile == "exposure-saturation":
            gamma = rng.uniform(0.8, 1.25)
            saturation = rng.uniform(0.7, 1.3)
            x = x ** gamma
            gray = (x * np.array([0.299, 0.587, 0.114], np.float32)).sum(2, keepdims=True)
            x = gray + saturation * (x - gray)
        else:
            gains = np.array([rng.uniform(0.9, 1.1) for _ in range(3)], np.float32)
            x = x * gains[None, None, :]
    elif profile == "saturation":
        gray = (x * np.array([0.299, 0.587, 0.114], np.float32)).sum(2, keepdims=True)
        x = gray + 1.25 * (x - gray)
    elif profile == "color-difference":
        delta = 0.15 * (x[:, :, 0] - (x[:, :, 1] + x[:, :, 2]) / 2)
        x[:, :, 0] += delta
        x[:, :, 1] -= delta / 2
        x[:, :, 2] -= delta / 2
    elif profile == "gamma":
        x = x ** 1.2
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


class ColorSchedule:
    def __init__(self, profile, seed):
        if profile not in PROFILES:
            raise ValueError(profile)
        self.profile, self.seed = profile, seed
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def apply(self, image, index):
        return apply_color(image, self.profile, seed=self.seed,
                           epoch=int(self.epoch.item()), index=index)
