import numpy as np
from PIL import Image
from tempfile import TemporaryDirectory
from pathlib import Path

from color_processing import apply_color, FIXED, RANDOM
from integrated_color_trial import MODEL, HARD_NEGATIVE
from signal_imvisible import SignalImages, with_color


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


def test_external_signal_uses_fixed_color_on_test_only_when_requested():
    with TemporaryDirectory() as tmp:
        image_dir = Path(tmp)
        Image.new("RGB", (256, 512), (60, 100, 150)).save(image_dir / "x.png")
        records = [{"file": "x.png", "light": "Red"}]
        original = SignalImages(records, image_dir)
        fixed_train, fixed_test, _ = with_color((original, original, {}), "saturation", 42)
        random_train, random_test, _ = with_color((original, original, {}), "white-balance", 42)
        assert not np.array_equal(fixed_test[0][0].numpy(), original[0][0].numpy())
        assert np.array_equal(random_test[0][0].numpy(), original[0][0].numpy())
        assert fixed_train.color_schedule is not None and random_train.color_schedule is not None
