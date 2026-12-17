"""Input color representation for the matched RGB/HSV experiment."""

import torch


def rgb_to_hsv(image):
    """Convert RGB in [0, 1] to HSV with one normalized turn of hue."""
    red, green, blue = image.unbind(dim=-3)
    value, channel = image.max(dim=-3)
    chroma = value - image.amin(dim=-3)
    scale = torch.where(chroma > 0, chroma, 1.0)
    hue = torch.where(channel == 0, (green - blue) / scale,
                      torch.where(channel == 1, (blue - red) / scale + 2,
                                  (red - green) / scale + 4))
    hue = torch.where(chroma > 0, hue.remainder(6) / 6, 0.0)
    saturation = chroma / torch.where(value > 0, value, 1.0)
    return torch.stack((hue, saturation, value), dim=-3)


def hsv_sample(sample):
    return {**sample, "image": rgb_to_hsv(sample["image"])}


def input_transform(color_space):
    return {"rgb": None, "hsv": hsv_sample}[color_space]
