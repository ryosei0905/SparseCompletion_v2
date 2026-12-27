"""One signal experiment versus the saved main-only control."""

EXPERIMENT_SLUG = "signal_imvisible_pretraining_v1"
VARIANTS = {
    "imvisible-pretraining": {"training_options": {"imvisible_pretrain_epochs": 15}},
}
