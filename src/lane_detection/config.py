"""Configuration for the classical lane pipeline (dataclass + YAML + CLI)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Settings:
    # Canny + blur
    blur_ksize: int = 5
    canny_low: int = 50
    canny_high: int = 150
    # ROI trapezoid as fractions of (width, height): bottom-left, bottom-right,
    # top-right, top-left — the road region below the horizon.
    roi: tuple[tuple[float, float], ...] = ((0.05, 1.0), (0.95, 1.0), (0.58, 0.55), (0.42, 0.55))
    # Hough transform
    hough_threshold: int = 30
    hough_min_line_length: int = 25
    hough_max_line_gap: int = 15
    # Line fitting / separation
    min_abs_slope: float = (
        0.35  # |dx/dy|? no: |dy/dx| filter — see pipeline (segments stored as x1,y1,x2,y2)
    )
    # Temporal smoothing
    smoothing_alpha: float = 0.25  # EMA weight on the new measurement
    hold_frames: int = 8  # keep last good line this many missed frames
    # Output line extent (fractions of height)
    line_top_frac: float = 0.55
    line_bottom_frac: float = 0.98

    def validate(self) -> Settings:
        if self.blur_ksize < 1 or self.blur_ksize % 2 == 0:
            raise ValueError("blur_ksize must be a positive odd integer")
        if not 0 <= self.canny_low < self.canny_high <= 255:
            raise ValueError("need 0 <= canny_low < canny_high <= 255")
        if len(self.roi) != 4 or any(
            not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in self.roi
        ):
            raise ValueError("roi must be 4 (x,y) fractions within [0,1]")
        if (
            self.hough_threshold < 1
            or self.hough_min_line_length < 1
            or self.hough_max_line_gap < 0
        ):
            raise ValueError("invalid Hough parameters")
        if not 0.0 < self.smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must be in (0,1]")
        if self.hold_frames < 0:
            raise ValueError("hold_frames must be >= 0")
        if not 0.0 <= self.line_top_frac < self.line_bottom_frac <= 1.0:
            raise ValueError("need 0 <= line_top_frac < line_bottom_frac <= 1")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> Settings:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        if "roi" in data:
            data["roi"] = tuple(tuple(p) for p in data["roi"])
        return cls(**data).validate()


def load_settings(path: str | Path | None = None, **overrides) -> Settings:
    base = Settings.from_yaml(path) if path else Settings()
    known = {f.name for f in fields(Settings)}
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in known:
            raise ValueError(f"Unknown setting: {key}")
        setattr(base, key, value)
    return base.validate()
