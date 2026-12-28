"""Isolated experiment against same-condition main-only."""

EXPERIMENT_SLUG = 'signal_supervised_contrastive_v1'
VARIANTS = {'supervised-contrastive': {'model_options': {'signal_embedding': True},
 'training_options': {'contrastive_weight': 0.1}}}
