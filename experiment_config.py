"""One active controlled comparison; other optional code paths are disabled."""

EXPERIMENT_SLUG = "signal_multiscale_head_v1"
VARIANTS = {
  "intermediate-signal-features": {
    "model_options": {
      "signal_multiscale": True
    }
  }
}
