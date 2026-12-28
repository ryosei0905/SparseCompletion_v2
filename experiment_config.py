"""Isolated experiment against same-condition main-only."""

EXPERIMENT_SLUG = 'signal_pretraining_hard_negative_v1'
VARIANTS = {'pretraining-hard-negative': {'training_options': {'imvisible_pretrain_epochs': 15,
                      'hard_negative_fraction': 0.25,
                      'hard_negative_weight': 0.5}}}
