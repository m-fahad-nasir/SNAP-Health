"""
Camera motion analysis with optical flow.

Tracks corners between consecutive sampled frames and saves the camera motion,
the motion of the stem region and their difference, in pixels:

    outputs/optical_flow/Plant_A.csv
    outputs/optical_flow/Plant_A/*.jpg     motion vectors (--save-frames)

The frames are sampled at 2 FPS by default; change it with --fps.

Example
-------
python scripts/optical_flow.py --videos data/videos
python scripts/optical_flow.py --videos "data/videos/Plant A.mp4" --fps 5 --save-frames
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snap_health.optical_flow import draw_flow, motion  # noqa: E402
from snap_health.video import VideoSampler, list_videos, plant_name  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="a video, or a folder of videos")
    ap.add_argument("--out", default="outputs/optical_flow")
    ap.add_argument("--fps", type=float, default=2.0, help="sampling rate (default: 2)")
    ap.add_argument("--max-corners", type=int, default=200, help="corners tracked per frame pair")
    ap.add_argument("--window", type=int, default=21, help="Lucas-Kanade window size in pixels of the downscaled frame")
    ap.add_argument("--save-frames", action="store_true", help="also save frames with motion vectors")
    args = ap.parse_args()

    videos = list_videos(Path(args.videos))
    if not videos:
        sys.exit(f"No videos found in {args.videos}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    options = {"max_corners": args.max_corners, "window": args.window}
    for video in videos:
        plant = plant_name(video)
        sampler = VideoSampler(video, args.fps)
        rows, previous = [], None
        for index, frame in tqdm(sampler, total=sampler.total, desc=plant):
            if previous is not None:
                metrics = motion(previous, frame, **options)
                if metrics:
                    rows.append({"frame": index, "level": sampler.level(index), **metrics})
                if args.save_frames:
                    (out / plant).mkdir(exist_ok=True)
                    cv2.imwrite(str(out / plant / f"frame_{index:06d}.jpg"), draw_flow(previous, frame, **options))
            previous = frame
        if not rows:
            print(f"{plant}: nothing could be tracked")
            continue
        with open(out / f"{plant}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        mean = sum(r["magnitude"] for r in rows) / len(rows)
        print(f"{plant}: {len(rows)} of {sampler.total - 1} frame pairs tracked, mean camera motion {mean:.1f} px -> {out / f'{plant}.csv'}")


if __name__ == "__main__":
    main()
