"""One active controlled comparison; other optional code paths are disabled."""

EXPERIMENT_SLUG = "depth_five_stage_decoder_v1"
VARIANTS = {
  "full-resolution-depth": {
    "model_options": {
      "full_resolution_depth": True
    }
  }
}
