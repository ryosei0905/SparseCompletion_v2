"""One signal experiment versus the saved main-only control."""

EXPERIMENT_SLUG = "signal_color_preprocessing_v1"
VARIANTS = {
    "saturation": {"color_profile": "saturation"},
    "clahe": {"color_profile": "clahe"},
    "color-difference": {"color_profile": "color-difference"},
    "gamma": {"color_profile": "gamma"},
    "exposure-saturation": {"color_profile": "exposure-saturation"},
    "white-balance": {"color_profile": "white-balance"},
}
