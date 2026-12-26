"""Only the false-Green training loss differs from main-only in this branch."""

EXPERIMENT_SLUG = "signal_cost_sensitive_v1"
VARIANTS = {
    "false-green-penalty": {
        "training_options": {"unsafe_green_penalty": 0.5},
    },
}
