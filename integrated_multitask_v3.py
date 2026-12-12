"""Add independent angle supervision to the matched integrated V2 model."""

from integrated_multitask_v2 import Integration, V2, main


V3 = Integration(
    branch="2026-12-13-integrated-multitask-v3",
    experiment="integrated_multitask_v3",
    profile="integrated-v3",
    model_options={**V2.model_options, "direct_angle": True},
    geometry={**V2.geometry, "direct_angle": 1.0},
)


if __name__ == "__main__":
    main(V3)
