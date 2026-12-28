"""Isolated experiment against same-condition main-only."""

EXPERIMENT_SLUG = 'signal_partial_auc_v1'
VARIANTS = {'partial-auc': {'training_options': {'partial_auc_weight': 0.2}}}
