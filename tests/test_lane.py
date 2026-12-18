"""Pipeline tests on synthetic roads with known ground-truth geometry.

Synthetic scenes are labelled as such everywhere — they verify the classical
stages (Canny/ROI/Hough/fit/smoothing) deterministically, not real-world
robustness (see README limitations).
"""

import cv2
import numpy as np
import pytest

from lane_detection.config import Settings, load_settings
from lane_detection.generate import lane_line_points, synthetic_road
from lane_detection.pipeline import (
    detect_lanes,
    fit_lane,
    preprocess,
    roi_polygon,
    separate_segments,
)
from lane_detection.smoothing import LaneSmoother
from lane_detection.video import build_stage_montage, process_frame, process_video


def test_detects_both_lanes_on_clear_synthetic_road():
    img = synthetic_road()
    result = detect_lanes(img, Settings())
    assert result.left is not None and result.right is not None
    (lx_top, _ly_top), (lx_bot, _ly_bot) = lane_line_points(side="left")
    (rx_top, _), (rx_bot, _) = lane_line_points(side="right")
    # Fitted endpoints should land near the analytic ground truth.
    assert abs(result.left.x_top - lx_top) < 45
    assert abs(result.left.x_bottom - lx_bot) < 45
    assert abs(result.right.x_top - rx_top) < 45
    assert abs(result.right.x_bottom - rx_bot) < 45
    assert result.left.slope < 0 < result.right.slope  # sign convention


def test_solid_lines_also_detected():
    result = detect_lanes(synthetic_road(dash=False), Settings())
    assert result.left is not None and result.right is not None


def test_no_lane_on_blank_road_returns_none():
    blank = np.full((540, 960, 3), 70, dtype=np.uint8)  # flat asphalt colour
    result = detect_lanes(blank, Settings())
    assert result.left is None and result.right is None


def test_preprocess_stages_and_roi():
    img = synthetic_road()
    stages = preprocess(img, Settings())
    assert set(stages) == {"grayscale", "blur", "canny", "roi_mask", "edges"}
    assert stages["edges"].shape == img.shape[:2]
    # ROI polynomial has 4 corners inside the frame
    poly = roi_polygon(img.shape, Settings().roi)
    assert poly.shape == (4, 2)
    assert (poly[:, 0] >= 0).all() and (poly[:, 0] < img.shape[1]).all()


def test_separation_rejects_horizontal_segments():
    # One steep-left, one steep-right, one horizontal clutter segment.
    segs = np.array(
        [
            [280.0, 420, 400, 300],  # left lane, stored bottom-first (order must not matter)
            [800.0, 300, 700, 400],  # left-leaning but right-of-centre → rejected by position
            [700.0, 300, 820, 400],  # right lane: dx/dy > 0 top→bottom
            [100.0, 200, 400, 210],  # near-horizontal → rejected by slope filter
        ]
    )
    left, right = separate_segments(segs, width=960, min_abs_slope=0.35)
    assert len(left) == 1 and len(right) == 1


def test_robust_fit_ignores_outlier_segment():
    good = np.array([[200.0, 500, 400, 300]])  # left lane truth
    outlier = np.array([[700.0, 480, 760, 320]])  # far-off segment
    clean = fit_lane(np.tile(good, (6, 1)), "left", 540, Settings())
    polluted = fit_lane(np.vstack([np.tile(good, (6, 1)), outlier]), "left", 540, Settings())
    assert clean is not None and polluted is not None
    assert abs(polluted.x_bottom - clean.x_bottom) < 60


def test_smoother_ema_and_hold_then_drop():
    settings = Settings(smoothing_alpha=0.5, hold_frames=2)
    from lane_detection.pipeline import LaneLine, LaneResult

    def lane(side, slope, intercept):
        return LaneLine(
            slope * 300 + intercept, 300, slope * 530 + intercept, 530, side, slope, intercept
        )

    sm = LaneSmoother(settings)
    r1 = sm.update(LaneResult(left=lane("left", -0.8, 500)))
    assert r1.left.slope == pytest.approx(-0.8)
    r2 = sm.update(LaneResult(left=lane("left", -0.4, 500)))
    assert r2.left.slope == pytest.approx(-0.6)  # EMA midpoint
    # Missing for 2 frames: held. Third miss: dropped (honest loss signal).
    assert sm.update(LaneResult()).left is not None
    assert sm.update(LaneResult()).left is not None
    assert sm.update(LaneResult()).left is None


def test_video_roundtrip(tmp_path):
    src = synthetic_road()
    vid = tmp_path / "in.avi"
    writer = cv2.VideoWriter(
        str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (src.shape[1], src.shape[0])
    )
    for _ in range(12):
        writer.write(src)
    writer.release()
    out = tmp_path / "out.avi"
    stats = process_video(str(vid), Settings(), output=str(out), max_frames=12)
    assert stats.frames == 12
    assert stats.left_detected >= 10 and stats.right_detected >= 10
    assert stats.mean_fps > 0
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None


def test_stage_montage_and_process_frame():
    # Montage must build even when a shadow occludes part of a lane
    # (classical CV limitation, documented) — shape is the assertion there.
    shadowed = synthetic_road(shadow=True, noise=10.0, seed=3)
    montage = build_stage_montage(shadowed, Settings())
    assert montage.ndim == 3 and montage.size > 0
    # On a noisy but unshadowed scene the pipeline still finds lanes.
    img = synthetic_road(noise=10.0, seed=3)
    annotated, result = process_frame(img, Settings(), LaneSmoother(Settings()))
    assert annotated.shape == img.shape
    assert result.left is not None and result.right is not None


def test_config_validation():
    with pytest.raises(ValueError):
        Settings(canny_low=200, canny_high=100).validate()
    with pytest.raises(ValueError):
        Settings(blur_ksize=4).validate()
    with pytest.raises(ValueError):
        load_settings(bogus=1)
