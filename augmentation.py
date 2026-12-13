"""Train-only RGB and horizontal reflection, keyed by seed, epoch and sample."""

import random

import torch


PROFILES = {
    "photometric": {"rgb_probability": 0.8, "brightness": 0.15, "contrast": 0.10, "flip_probability": 0.0},
    "photometric-flip": {"rgb_probability": 0.8, "brightness": 0.15, "contrast": 0.10, "flip_probability": 0.5},
}


class TrainingAugmentation:
    def __init__(self, profile, seed):
        self.settings = PROFILES[profile]
        self.seed = seed
        # Persistent Windows data-loader workers must see the new epoch before iteration.
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def parameters(self, index):
        rng = random.Random(f"{self.seed}:{self.epoch.item()}:{index}")
        flip = rng.random() < self.settings["flip_probability"]
        if rng.random() >= self.settings["rgb_probability"]:
            return flip, 1.0, 1.0
        brightness = self.settings["brightness"]
        contrast = self.settings["contrast"]
        return flip, rng.uniform(1 - brightness, 1 + brightness), rng.uniform(1 - contrast, 1 + contrast)


def reflect_keypoints(points, width):
    # Mirror continuous COCO coordinates. Swap sides within the end and start pairs.
    padded = points + [[0, 0, 0]] * (4 - len(points))
    return [[width - x, y, v] if v > 0 else [x, y, v]
            for x, y, v in (padded[j] for j in (1, 0, 3, 2))]
