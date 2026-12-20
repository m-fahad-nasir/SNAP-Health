"""Frame sampling and canopy-level assignment (manuscript Section 3.2)."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterator, List, Tuple

import cv2
import numpy as np

LEVELS = ("Low", "Mid", "High")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


class VideoSampler:
    """Iterate over a video at a fixed rate, yielding (index, frame). The index starts at 1."""

    def __init__(self, path: Path, fps: float = 2.0):
        self.path = Path(path)
        self.target_fps = fps
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.path}")
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        self.step = max(1, int(round(source_fps / fps)))
        self.total = math.ceil(raw_frames / self.step)

    def __iter__(self) -> Iterator[Tuple[int, np.ndarray]]:
        cap = cv2.VideoCapture(str(self.path))
        raw = index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if raw % self.step == 0:
                    index += 1
                    yield index, frame
                raw += 1
        finally:
            cap.release()

    def level(self, index: int) -> str:
        return canopy_level(index, self.total)


def canopy_level(index: int, total: int) -> str:
    """Canopy level of a sampled frame.

    The scan moves from the stem base to the canopy, so three equal and
    consecutive parts of the video correspond to Low, Mid and High.
    """
    low_end = max(1, int(round(total / 3)))
    mid_end = max(low_end + 1, int(round(2 * total / 3)))
    if index <= low_end:
        return "Low"
    return "Mid" if index <= mid_end else "High"


def plant_name(path: Path) -> str:
    """'Plant A - Scan.mp4' -> 'Plant_A'; any other name keeps its stem."""
    m = re.search(r"plant[ _-]*([a-z0-9]+)", Path(path).stem, flags=re.IGNORECASE)
    return f"Plant_{m.group(1).upper()}" if m else Path(path).stem.replace(" ", "_")


def list_videos(path: Path) -> List[Path]:
    """A single video, or every video in a folder."""
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    return [path]
