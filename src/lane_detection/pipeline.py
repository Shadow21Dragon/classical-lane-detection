"""Classical lane-detection pipeline — no deep learning.

Stages (each independently testable, each visualisable):
  grayscale → Gaussian blur → Canny edges → ROI mask → Hough segments →
  left/right separation → robust line fit (x = m·y + b, fitted per side).

Design notes
------------
- Lane lines are near-vertical in image space, so we fit **x as a function of
  y** (x = m·y + b): for the left lane m < 0 (x shrinks toward the bottom-left
  as y grows), for the right lane m > 0. Segments are classified by the sign
  of dx/dy *and* by which half of the image their midpoint sits in — slope
  alone misclassifies short clutter segments.
- Fitting is **robust**: length-weighted least squares, then one reweighting
  pass dropping points with residuals > 2.5×MAD. A single shadow edge segment
  shouldn't be able to drag the lane.
- Temporal smoothing lives in `smoothing.py`; this module is stateless per
  frame, which is what makes unit tests deterministic.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LaneLine:
    x_top: float
    y_top: float
    x_bottom: float
    y_bottom: float
    side: str  # "left" | "right"
    slope: float  # dx/dy of the fitted line
    intercept: float  # x = slope*y + intercept
    n_segments: int = 0

    def as_points(self) -> tuple[tuple[int, int], tuple[int, int]]:
        return (
            (round(float(self.x_top)), round(float(self.y_top))),
            (round(float(self.x_bottom)), round(float(self.y_bottom))),
        )


@dataclass
class LaneResult:
    left: LaneLine | None = None
    right: LaneLine | None = None
    stages: dict[str, np.ndarray] = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.stages is None:
            self.stages = {}


def roi_polygon(shape: tuple[int, ...], roi: tuple[tuple[float, float], ...]) -> np.ndarray:
    h, w = shape[:2]
    return np.array([[int(x * w), int(y * h)] for x, y in roi], dtype=np.int32)


def preprocess(frame_bgr: np.ndarray, settings: Settings) -> dict[str, np.ndarray]:
    """grayscale → blur → Canny → ROI-masked edges. Returns all stages."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (settings.blur_ksize, settings.blur_ksize), 0)
    edges = cv2.Canny(blurred, settings.canny_low, settings.canny_high)
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, [roi_polygon(frame_bgr.shape, settings.roi)], 255)
    roi_edges = cv2.bitwise_and(edges, mask)
    return {
        "grayscale": gray,
        "blur": blurred,
        "canny": edges,
        "roi_mask": mask,
        "edges": roi_edges,
    }


def hough_segments(roi_edges: np.ndarray, settings: Settings) -> np.ndarray:
    """Probabilistic Hough → (N, 4) array of x1,y1,x2,y2 (empty if none)."""
    lines = cv2.HoughLinesP(
        roi_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=settings.hough_threshold,
        minLineLength=settings.hough_min_line_length,
        maxLineGap=settings.hough_max_line_gap,
    )
    if lines is None:
        return np.empty((0, 4), dtype=np.float64)
    # OpenCV ≤4 returns (N,1,4); OpenCV 5 returns (N,4) — accept both.
    return np.asarray(lines, dtype=np.float64).reshape(-1, 4)


def separate_segments(
    segments: np.ndarray, width: int, min_abs_slope: float
) -> tuple[np.ndarray, np.ndarray]:
    """Split Hough segments into left/right lane candidates.

    A segment belongs to the left lane if dx/dy < 0 (leaning left going down)
    and its midpoint is left of centre — and symmetrically for right. Near-
    horizontal segments (|dy/dx| small, i.e. |dx/dy| large) are rejected:
    with x=f(y) parametrisation we keep segments that are steep in y.
    """
    left, right = [], []
    if len(segments) == 0:
        return np.empty((0, 4)), np.empty((0, 4))
    # Hough endpoint order is arbitrary, and dx/dy flips sign if a segment is
    # stored bottom-to-top. Normalise every segment to top→bottom first so
    # slope signs are comparable (left lane: dx/dy < 0, right lane: > 0).
    segs = segments.copy()
    swap = segs[:, 3] < segs[:, 1]
    segs[swap] = segs[swap][:, [2, 3, 0, 1]]
    x1, y1, x2, y2 = segs[:, 0], segs[:, 1], segs[:, 2], segs[:, 3]
    dx, dy = x2 - x1, y2 - y1
    with np.errstate(divide="ignore", invalid="ignore"):
        slope_xy = np.where(dy != 0, dx / np.where(dy == 0, 1, dy), np.inf)  # dx/dy
    mid_x = 0.5 * (x1 + x2)
    for seg, s, mx in zip(segs, slope_xy, mid_x):
        if abs(s) < 1e-9 or abs(s) > (1.0 / max(min_abs_slope, 1e-9)):
            continue  # too horizontal (or degenerate) for a lane line
        if s < 0 and mx < width * 0.55:
            left.append(seg)
        elif s > 0 and mx > width * 0.45:
            right.append(seg)
    return (
        np.array(left).reshape(-1, 4) if left else np.empty((0, 4)),
        np.array(right).reshape(-1, 4) if right else np.empty((0, 4)),
    )


def fit_lane(segments: np.ndarray, side: str, height: int, settings: Settings) -> LaneLine | None:
    """Robust weighted fit x = m·y + b over segment endpoints, extrapolated
    to the configured y-range."""
    if len(segments) == 0:
        return None
    ys = np.concatenate([segments[:, 1], segments[:, 3]])
    xs = np.concatenate([segments[:, 0], segments[:, 2]])
    lengths = np.hypot(segments[:, 2] - segments[:, 0], segments[:, 3] - segments[:, 1])
    weights = np.concatenate([lengths, lengths])

    def wls(xv, yv, wv):
        # np.polyfit with weights multiplies residuals by w.
        return np.polyfit(yv, xv, 1, w=np.sqrt(wv))

    try:
        m, b = wls(xs, ys, weights)
    except (np.linalg.LinAlgError, ValueError):
        return None
    # One robust reweighting pass: drop endpoints far from the first fit.
    resid = np.abs(xs - (m * ys + b))
    mad = np.median(resid) + 1e-9
    keep = resid <= max(2.5 * 1.4826 * mad, 4.0)
    if keep.sum() >= 4 and keep.sum() < len(xs):
        try:
            m, b = wls(xs[keep], ys[keep], weights[keep])
        except (np.linalg.LinAlgError, ValueError):
            pass
    y_top = settings.line_top_frac * height
    y_bottom = settings.line_bottom_frac * height
    return LaneLine(
        x_top=m * y_top + b,
        y_top=y_top,
        x_bottom=m * y_bottom + b,
        y_bottom=y_bottom,
        side=side,
        slope=float(m),
        intercept=float(b),
        n_segments=len(segments),
    )


def detect_lanes(
    frame_bgr: np.ndarray, settings: Settings, return_stages: bool = False
) -> LaneResult:
    """Full single-frame detection. Returns smoothed-ready raw lane fits."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("frame must be a non-empty image array")
    h, w = frame_bgr.shape[:2]
    stages = preprocess(frame_bgr, settings)
    segments = hough_segments(stages["edges"], settings)
    left_segs, right_segs = separate_segments(segments, w, settings.min_abs_slope)
    result = LaneResult(
        left=fit_lane(left_segs, "left", h, settings),
        right=fit_lane(right_segs, "right", h, settings),
    )
    if return_stages:
        result.stages = stages
    logger.debug("segments=%d left=%d right=%d", len(segments), len(left_segs), len(right_segs))
    return result


def draw_lanes(
    frame_bgr: np.ndarray,
    result: LaneResult,
    left_colour=(0, 255, 0),
    right_colour=(0, 255, 255),
    thickness: int = 4,
) -> np.ndarray:
    out = frame_bgr.copy()
    for lane, colour in ((result.left, left_colour), (result.right, right_colour)):
        if lane is not None:
            cv2.line(out, lane.as_points()[0], lane.as_points()[1], colour, thickness, cv2.LINE_AA)
    return out
