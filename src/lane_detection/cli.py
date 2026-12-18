"""Command-line entry point.

Examples:
  lane-detect image road.jpg -o out/annotated.jpg
  lane-detect video road.mp4 -o out/annotated.mp4 --max-frames 300
  lane-detect stages road.jpg -o out/stages.png
  lane-detect synthetic --output-dir examples/generated   # reproducible demo scenes
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2

from .config import load_settings
from .generate import synthetic_road
from .logging_config import setup_logging
from .pipeline import detect_lanes, draw_lanes
from .video import build_stage_montage, process_video

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lane-detect", description="Classical (non-DL) lane detection")
    sub = p.add_subparsers(dest="command", required=True)

    for name in ("image", "video"):
        sp = sub.add_parser(name)
        sp.add_argument("input")
        sp.add_argument("-o", "--output", default=None)
        sp.add_argument("--config", default=None)
        sp.add_argument("--canny-low", type=int, default=None)
        sp.add_argument("--canny-high", type=int, default=None)
    sub.choices["video"].add_argument("--max-frames", type=int, default=None)
    sub.choices["video"].add_argument("--show", action="store_true")

    st = sub.add_parser("stages", help="write a per-stage montage image")
    st.add_argument("input")
    st.add_argument("-o", "--output", required=True)
    st.add_argument("--config", default=None)

    sy = sub.add_parser("synthetic", help="generate synthetic demo road scenes")
    sy.add_argument("--output-dir", default="examples/generated")
    return p


def _settings(args):
    return load_settings(
        getattr(args, "config", None),
        canny_low=getattr(args, "canny_low", None),
        canny_high=getattr(args, "canny_high", None),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging()
    if args.command == "image":
        frame = cv2.imread(args.input)
        if frame is None:
            raise RuntimeError(f"Could not read image: {args.input}")
        settings = _settings(args)
        result = detect_lanes(frame, settings)
        annotated = draw_lanes(frame, result)
        out = args.output or "annotated.jpg"
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(out, annotated)
        print(
            json.dumps(
                {
                    "left": result.left.__dict__ if result.left else None,
                    "right": result.right.__dict__ if result.right else None,
                    "output": out,
                },
                indent=2,
                default=str,
            )
        )
        return 0
    if args.command == "video":
        settings = _settings(args)
        stats = process_video(
            args.input, settings, output=args.output, max_frames=args.max_frames, show=args.show
        )
        print(json.dumps(stats.__dict__, indent=2))
        return 0
    if args.command == "stages":
        frame = cv2.imread(args.input)
        if frame is None:
            raise RuntimeError(f"Could not read image: {args.input}")
        montage = build_stage_montage(frame, _settings(args))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.output, montage)
        print(f"Wrote stage montage: {args.output}")
        return 0
    if args.command == "synthetic":
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "road_clear.png"), synthetic_road())
        cv2.imwrite(str(out / "road_shadow.png"), synthetic_road(shadow=True, seed=3))
        cv2.imwrite(str(out / "road_noise.png"), synthetic_road(noise=18.0, seed=5))
        print(f"Wrote synthetic scenes to {out}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
