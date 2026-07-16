# HM-YOLO, AGPL-3.0 license
"""Compatibility package backing the public :mod:`hm_yolo` API."""

import os

__version__ = "0.1.0"

# Set before importing PyTorch/OpenCV-backed modules to avoid CPU thread oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")

from ultralytics.models import YOLO
from ultralytics.utils import ASSETS, SETTINGS
from ultralytics.utils.checks import check_yolo as checks
from ultralytics.utils.downloads import download

settings = SETTINGS
__all__ = ("__version__", "ASSETS", "YOLO", "checks", "download", "settings")
