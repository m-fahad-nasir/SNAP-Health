"""
Step 2 - Video to leaf crops.

Samples each video at a fixed rate, detects the leaves in every sampled frame,
scores their sharpness and saves the Top-K largest leaves per frame, sorted by
canopy level:

    outputs/leaves/Plant_A/{Low,Mid,High}/frame_000001_top1_conf0.92_lap146.jpg
    outputs/leaves/Plant_A/detections.csv     every detected leaf

Example
-------
python scripts/02_extract_leaves.py --videos data/videos --weights weights/snap_health_leaf_yolo26l.pt
python scripts/02_extract_leaves.py --videos "data/videos/Plant A.mp4" --weights <best.pt> --save-video
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snap_health.detection import detect_leaves, draw_leaves  # noqa: E402
from snap_health.video import LEVELS, VideoSampler, list_videos, plant_name  # noqa: E402

FIELDS = ["frame", "level", "rank", "confidence", "x1", "y1", "x2", "y2", "area", "sharpness", "sharp", "crop"]


def process(video: Path, model, args) -> None:
    plant = plant_name(video)
    out = Path(args.out) / plant
    for level in LEVELS:
        (out / level).mkdir(parents=True, exist_ok=True)
        for old in (out / level).glob("frame_*.jpg"):  # crops of an earlier run
            old.unlink()
    sampler = VideoSampler(video, args.fps)
    writer = None
    if args.save_video:
        writer = cv2.VideoWriter(str(out / f"{plant}_detections.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.fps, sampler.size)
    rows = []
    for index, frame in tqdm(sampler, total=sampler.total, desc=plant):
        level = sampler.level(index)
        leaves = detect_leaves(model, frame, args.conf, args.imgsz, args.device)
        for rank, leaf in enumerate(leaves, start=1):
            name = ""
            if rank <= args.top_k:
                name = f"frame_{index:06d}_top{rank}_conf{leaf.conf:.2f}_lap{int(leaf.sharpness)}.jpg"
                cv2.imwrite(str(out / level / name), leaf.crop(frame))
            rows.append([index, level, rank, round(leaf.conf, 4), leaf.x1, leaf.y1, leaf.x2, leaf.y2,
                         leaf.area, round(leaf.sharpness, 2), leaf.sharpness >= args.sharpness, name])
        if writer:
            caption = [f"Frame: {index} / {sampler.total}", f"Canopy level: {level}"]
            writer.write(draw_leaves(frame, leaves, args.top_k, args.sharpness, caption))
    if writer:
        writer.release()

    with open(out / "detections.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([FIELDS, *rows])
    sharp, saved = sum(r[10] for r in rows), sum(bool(r[11]) for r in rows)
    print(f"{plant}: {sampler.total} frames, {len(rows)} leaves detected, {sharp} sharp, "
          f"{saved} Top-{args.top_k} crops -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="a video, or a folder with one video per plant")
    ap.add_argument("--weights", required=True, help="leaf detector weights (.pt)")
    ap.add_argument("--out", default="outputs/leaves")
    ap.add_argument("--fps", type=float, default=2.0, help="sampling rate (default: 2)")
    ap.add_argument("--top-k", type=int, default=3, help="largest leaves kept per frame (default: 3)")
    ap.add_argument("--conf", type=float, default=0.65, help="detector confidence threshold")
    ap.add_argument("--imgsz", type=int, default=320, help="detector input size")
    ap.add_argument("--sharpness", type=float, default=90.0,
                    help="Laplacian variance from which a leaf counts as sharp (column 'sharp')")
    ap.add_argument("--device", help="GPU index or cpu (default: automatic)")
    ap.add_argument("--save-video", action="store_true", help="also write a video with the detections")
    args = ap.parse_args()

    videos = list_videos(Path(args.videos))
    if not videos:
        sys.exit(f"No videos found in {args.videos}")
    from ultralytics import YOLO
    model = YOLO(args.weights)
    for video in videos:
        process(video, model, args)


if __name__ == "__main__":
    main()
