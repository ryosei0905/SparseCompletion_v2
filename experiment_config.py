"""Isolated experiment against same-condition main-only."""

EXPERIMENT_SLUG = 'multitask_gradnorm_v1'
VARIANTS = {'gradnorm': {'model_options': {'task_balancing': 'gradnorm'}}}
