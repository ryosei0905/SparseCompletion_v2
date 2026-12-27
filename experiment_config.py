"""One signal experiment versus the saved main-only control."""

EXPERIMENT_SLUG = "signal_hard_negative_mining_v1"
VARIANTS = {
    "hard-negative": {"training_options": {"hard_negative_fraction": 0.25, "hard_negative_weight": 0.5}},
}
