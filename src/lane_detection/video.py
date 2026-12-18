"""Image/video processing entry points: detection + smoothing + FPS + output."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Settings
from .pipeline import LaneResult, detect_lanes, draw_lanes
from .smoothing import LaneSmoother

logger = logging.getLogger(__name__)


@dataclass
class VideoStats:
    frames: int = 0
    left_detected: int = 0
    right_detected: int = 0
    mean_fps: float = 0.0


class FpsMeter:
    def __init__(self) -> None:
        self._start = time.perf_counter()
        self.frames = 0

    def tick(self) -> None:
        self.frames += 1

    @property
    def fps(self) -> float:
        elapsed = time.perf_counter() - self._start
        return self.frames / elapsed if elapsed > 0 and self.frames else 0.0


def process_frame(
    frame: np.ndarray, settings: Settings, smoother: LaneSmoother
) -> tuple[np.ndarray, LaneResult]:
    raw = detect_lanes(frame, settings)
    smoothed = smoother.update(raw)
    return draw_lanes(frame, smoothed), smoothed


def process_image(frame: np.ndarray, settings: Settings) -> tuple[np.ndarray, LaneResult]:
    """Single image (no temporal state)."""
    result = detect_lanes(frame, settings)
    return draw_lanes(frame, result), result


def process_video(
    source: str,
    settings: Settings,
    output: str | None = None,
    max_frames: int | None = None,
    show: bool = False,
) -> VideoStats:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source!r}")
    writer = None
    smoother = LaneSmoother(settings)
    meter = FpsMeter()
    stats = VideoStats()
    try:
        while max_frames is None or stats.frames < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            annotated, result = process_frame(frame, settings, smoother)
            stats.frames += 1
            stats.left_detected += int(result.left is not None)
            stats.right_detected += int(result.right is not None)
            meter.tick()
            if writer is None and output:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(output, fourcc, 20.0, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open output video for writing: {output}")
            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow("Classical Lane Detection (q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    stats.mean_fps = round(meter.fps, 2)
    logger.info("Video done: %s", stats)
    return stats


def build_stage_montage(frame_bgr: np.ndarray, settings: Settings) -> np.ndarray:
    """Side-by-side grayscale | blur | canny | ROI edges (+ annotated overlay)."""
    result = detect_lanes(frame_bgr, settings, return_stages=True)
    stages = result.stages
    annotated = draw_lanes(frame_bgr, result)
    panels = []
    for img in (stages["grayscale"], stages["blur"], stages["canny"], stages["edges"]):
        panels.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    panels.append(annotated)
    h = panels[0].shape[0]
    panel_w = int(panels[0].shape[1] * 320 / h)
    resized = [cv2.resize(p, (panel_w, 320)) for p in panels]
    labels = ["grayscale", "gaussian blur", "canny edges", "ROI-masked edges", "detected lanes"]
    montage = cv2.hconcat(resized)
    for i, text in enumerate(labels):
        cv2.putText(
            montage,
            text,
            (i * panel_w + 8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return montage
