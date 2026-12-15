"""Train-only RGB and horizontal reflection, keyed by seed, epoch and sample."""

import random

import torch


RANDOM_FLIP = "random-flip"
PAIRED_FULL = "paired-full"
PAIRED_MATCHED = "paired-matched-updates"
PAIRED_PROFILES = (PAIRED_FULL, PAIRED_MATCHED)
PROFILES = {
    "photometric": {"rgb_probability": 0.8, "brightness": 0.15, "contrast": 0.10, "flip_probability": 0.0},
    "photometric-flip": {"rgb_probability": 0.8, "brightness": 0.15, "contrast": 0.10, "flip_probability": 0.5},
}
PROFILES[RANDOM_FLIP] = {**PROFILES["photometric-flip"], "rgb_probability": 1.0}
for profile in PAIRED_PROFILES:
    PROFILES[profile] = {**PROFILES[RANDOM_FLIP], "flip_probability": None}


def updates_per_epoch(profile, image_count, batch_size):
    if profile == PAIRED_FULL:
        return (2 * image_count + batch_size - 1) // batch_size
    return image_count // batch_size


class MatchedPairSampler(torch.utils.data.Sampler):
    """Use both orientations of sampled source images within the original update budget."""

    def __init__(self, image_count, batch_size, generator):
        if batch_size % 2:
            raise ValueError("Paired sampling requires an even batch size")
        self.image_count = image_count
        self.sample_count = updates_per_epoch(PAIRED_MATCHED, image_count, batch_size) * batch_size
        self.generator = generator

    def __len__(self):
        return self.sample_count

    def __iter__(self):
        sources = torch.randperm(self.image_count, generator=self.generator)[:self.sample_count // 2]
        indices = (sources[:, None] * 2 + torch.arange(2)).flatten()
        order = torch.randperm(self.sample_count, generator=self.generator)
        return iter(indices[order].tolist())


class TrainingAugmentation:
    def __init__(self, profile, seed):
        self.settings = PROFILES[profile]
        self.paired = profile in PAIRED_PROFILES
        self.seed = seed
        # Persistent Windows data-loader workers must see the new epoch before iteration.
        self.epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def parameters(self, index):
        rng = random.Random(f"{self.seed}:{self.epoch.item()}:{index}")
        flip_roll = rng.random()
        flip = bool(index % 2) if self.paired else flip_roll < self.settings["flip_probability"]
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
