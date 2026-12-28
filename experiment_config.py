"""Isolated experiment against same-condition main-only."""

EXPERIMENT_SLUG = 'signal_imvisible_mixing_hard_negative_v1'
VARIANTS = {'imvisible-mixing-hard-negative': {'training_options': {'external_signal_batch': [8, 4, 4],
                      'external_signal_weight': 0.5,
                      'hard_negative_fraction': 0.25,
                      'hard_negative_weight': 0.5}}}
