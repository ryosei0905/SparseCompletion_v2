"""Only the train-only signal-location auxiliary head differs from main-only."""

EXPERIMENT_SLUG = "signal_location_aux_v1"
VARIANTS = {
    "signal-location-aux": {
        "model_options": {"signal_location_aux": True},
        "training_options": {"signal_location_loss_weight": 0.5},
    },
}
