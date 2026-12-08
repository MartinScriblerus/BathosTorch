"""Package marker — see pipeline.py module docstring for the full step map."""

from pathlib import Path
import sys

_BACKEND_DIR = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
