"""Temporal smoothing for lane lines across video frames.

Per side: exponential moving average over (slope, intercept) when a new
measurement arrives; when detection is missing, hold the last good line for
up to `hold_frames` frames (brief occlusion/shadow), then drop it — holding
forever would draw lanes on empty road, which is worse than admitting loss.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .pipeline import LaneLine, LaneResult


@dataclass
class _SideState:
    lane: LaneLine | None = None
    missed: int = 0


class LaneSmoother:
    def __init__(self, settings: Settings) -> None:
        self.alpha = settings.smoothing_alpha
        self.hold_frames = settings.hold_frames
        self._left = _SideState()
        self._right = _SideState()

    def _update_side(self, state: _SideState, measured: LaneLine | None) -> LaneLine | None:
        if measured is None:
            state.missed += 1
            if state.lane is not None and state.missed <= self.hold_frames:
                return state.lane  # held through a brief dropout
            state.lane = None
            return None
        state.missed = 0
        if state.lane is None:
            state.lane = measured
            return measured
        a = self.alpha
        m = a * measured.slope + (1 - a) * state.lane.slope
        b = a * measured.intercept + (1 - a) * state.lane.intercept
        smoothed = LaneLine(
            x_top=m * measured.y_top + b,
            y_top=measured.y_top,
            x_bottom=m * measured.y_bottom + b,
            y_bottom=measured.y_bottom,
            side=measured.side,
            slope=float(m),
            intercept=float(b),
            n_segments=measured.n_segments,
        )
        state.lane = smoothed
        return smoothed

    def update(self, result: LaneResult) -> LaneResult:
        return LaneResult(
            left=self._update_side(self._left, result.left),
            right=self._update_side(self._right, result.right),
        )

    def reset(self) -> None:
        self._left, self._right = _SideState(), _SideState()
