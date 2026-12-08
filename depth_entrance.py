"""Test entrance-only local depth supervision alongside uniform full-image depth."""

from depth_near_range import baseline, main


ENTRANCE_SETTINGS = {"radius": 4, "min_pixels": 10, "beta": 0.5, "weight": 1.0}


if __name__ == "__main__":
    main(
        output_root=baseline.ROOT / ".local/depth_entrance_loss_v1",
        profile="entrance-only",
        loss_options={"entrance_depth_settings": ENTRANCE_SETTINGS},
        extra_sources=("depth_entrance.py",),
        description=__doc__,
    )
