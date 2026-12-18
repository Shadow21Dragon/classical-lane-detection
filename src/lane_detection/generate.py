"""Synthetic road scenes for tests/demos (labelled synthetic — not photos).

Draws a perspective road trapezoid with converging dashed lane lines, sky/
grass bands, optional shadow blob and noise. Because the ground-truth lane
geometry is known analytically, tests can assert endpoint positions instead
of eyeballing pictures.
"""

from __future__ import annotations

import cv2
import numpy as np


def lane_line_points(width: int = 960, height: int = 540, side: str = "left"):
    """Analytic ((x_top,y_top),(x_bottom,y_bottom)) for a lane line."""
    y_bottom = 0.98 * height
    y_top = 0.55 * height
    if side == "left":
        return (0.42 * width, y_top), (0.18 * width, y_bottom)
    return (0.58 * width, y_top), (0.82 * width, y_bottom)


def synthetic_road(
    width: int = 960,
    height: int = 540,
    dash: bool = True,
    shadow: bool = False,
    noise: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (135, 170, 120)  # grass (BGR)
    img[: int(0.42 * height), :] = (190, 170, 140)  # sky band
    # Road deliberately wider than the detector ROI (default trapezoid), so
    # asphalt edges fall outside the ROI — as in a typical dashcam view where
    # the ROI excludes the road shoulders.
    road = np.array(
        [
            [0.0, height],
            [width, height],
            [0.65 * width, 0.55 * height],
            [0.35 * width, 0.55 * height],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [road], (70, 70, 70))  # asphalt
    for side in ("left", "right"):
        (x1, y1), (x2, y2) = lane_line_points(width, height, side)
        if dash:
            for t in np.linspace(0.0, 1.0, 9)[:-1:2]:
                xa, ya = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                xb, yb = x1 + (t + 0.18) * (x2 - x1), y1 + (t + 0.18) * (y2 - y1)
                cv2.line(
                    img, (int(xa), int(ya)), (int(xb), int(yb)), (240, 240, 240), 5, cv2.LINE_AA
                )
        else:
            cv2.line(img, (int(x1), int(y1)), (int(x2), int(y2)), (240, 240, 240), 5, cv2.LINE_AA)
    if shadow:
        cv2.ellipse(
            img,
            (int(0.30 * width), int(0.72 * height)),
            (int(0.16 * width), int(0.05 * height)),
            0,
            0,
            360,
            (45, 45, 45),
            -1,
        )
    if noise > 0:
        n = rng.normal(0, noise, img.shape)
        img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    return img
