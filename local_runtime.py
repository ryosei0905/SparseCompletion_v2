"""Local paths for imported scripts and the shared pretrained cache."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def profile():
    return {"log_dir": "logs"}


def configure_runtime():
    cache = Path(os.environ.get("SPARSECOMPLETION_CACHE", ROOT / ".cache"))
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(cache / "torch"))
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    return ROOT
