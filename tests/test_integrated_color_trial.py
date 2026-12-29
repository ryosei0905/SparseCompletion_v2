import numpy as np

from color_processing import apply_color, FIXED, RANDOM
from integrated_color_trial import MODEL, HARD_NEGATIVE


def test_color_profiles_keep_rgb_shape_and_range():
    image = np.full((512, 256, 3), (60, 100, 150), dtype=np.uint8)
    for profile in (*FIXED, *RANDOM):
        result = apply_color(image, profile, seed=42, epoch=3, index=2)
        assert result.shape == image.shape and result.dtype == np.uint8
        assert result.min() >= 0 and result.max() <= 255


def test_random_color_is_reproducible_and_model_matches_d():
    image = np.full((16, 16, 3), (60, 100, 150), dtype=np.uint8)
    for profile in RANDOM:
        a = apply_color(image, profile, seed=42, epoch=3, index=2)
        b = apply_color(image, profile, seed=42, epoch=3, index=2)
        assert np.array_equal(a, b)
    assert MODEL.decoder == "lightweight" and MODEL.signal == "imvisible-v2"
    assert HARD_NEGATIVE["hard_negative_weight"] == 0.5
