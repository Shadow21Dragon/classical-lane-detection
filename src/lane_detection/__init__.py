"""Classical lane detection: grayscale→blur→Canny→ROI→Hough→robust fit."""

from .config import Settings, load_settings
from .pipeline import LaneLine, detect_lanes, draw_lanes
from .smoothing import LaneSmoother

__version__ = "1.0.0"
__all__ = [
    "LaneLine",
    "LaneSmoother",
    "Settings",
    "detect_lanes",
    "draw_lanes",
    "load_settings",
]
