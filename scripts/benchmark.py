"""Benchmark classical pipeline FPS on synthetic frames (labelled synthetic).

Usage: python scripts/benchmark.py [--frames 60] [--noise 10]
Method: process_frame (detect + smooth + draw) on repeated synthetic frames
after 5 warmup frames; reports mean/p95 ms and FPS on this machine.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lane_detection.config import Settings
from lane_detection.generate import synthetic_road
from lane_detection.smoothing import LaneSmoother
from lane_detection.video import process_frame


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--noise", type=float, default=10.0)
    args = ap.parse_args()

    settings = Settings()
    frame = synthetic_road(noise=args.noise, seed=11)
    smoother = LaneSmoother(settings)
    times = []
    for i in range(args.warmup + args.frames):
        t0 = time.perf_counter()
        _, result = process_frame(frame, settings, smoother)
        dt = (time.perf_counter() - t0) * 1000
        if i >= args.warmup:
            times.append(dt)
    times_sorted = sorted(times)
    print(f"synthetic road 960x540 (+noise={args.noise}), frames={args.frames}")
    print(
        f"mean {statistics.mean(times):.2f} ms | p50 {statistics.median(times):.2f} ms | "
        f"p95 {times_sorted[int(0.95 * len(times))]:.2f} ms -> ~{1000 / statistics.mean(times):.1f} FPS"
    )
    print(f"lanes detected: left={result.left is not None} right={result.right is not None}")
    print(f"machine: {platform.system()} {platform.machine()} | python {platform.python_version()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
