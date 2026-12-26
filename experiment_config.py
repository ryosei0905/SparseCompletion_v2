"""One active controlled comparison; other optional code paths are disabled."""

EXPERIMENT_SLUG = "angle_near_point_weight_v1"
VARIANTS = {
  "near-points-x2": {
    "training_options": {
      "near_point_weight": 2
    }
  }
}
