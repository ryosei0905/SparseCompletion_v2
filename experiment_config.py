"""One active controlled comparison; other optional code paths are disabled."""

EXPERIMENT_SLUG = "depth_predicted_entrance_v1"
VARIANTS = {
  "predicted-entrance-loss": {
    "training_options": {
      "predicted_entrance_depth_weight": 0.5
    }
  }
}
