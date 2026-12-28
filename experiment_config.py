"""One signal experiment versus the saved main-only control."""

EXPERIMENT_SLUG = "signal_learning_methods_v1"
VARIANTS = {
    "gradnorm": {"model_options": {"task_balancing": "gradnorm"}},
    "famo": {"model_options": {"task_balancing": "famo"}},
    "partial-auc": {"training_options": {"partial_auc_weight": 0.2}},
    "supervised-contrastive": {
        "model_options": {"signal_embedding": True},
        "training_options": {"contrastive_weight": 0.1}},
    "separate-signal-projection": {
        "model_options": {"signal_separate_projection": True}},
    "pretraining-hard-negative": {
        "training_options": {"imvisible_pretrain_epochs": 15,
                             "hard_negative_fraction": 0.25,
                             "hard_negative_weight": 0.5}},
    "imvisible-mixing-hard-negative": {
        "training_options": {"external_signal_batch": [8, 4, 4],
                             "external_signal_weight": 0.5,
                             "hard_negative_fraction": 0.25,
                             "hard_negative_weight": 0.5}},
}
