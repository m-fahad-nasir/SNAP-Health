"""Leaf detection, sharpness scoring and Top-K selection (manuscript Sections 3.2-3.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

TOP_COLORS = [(255, 0, 255), (0, 255, 255), (255, 255, 0)]  # BGR, ranks 1-3
OTHER_COLOR = (0, 0, 240)
BLURRY_COLOR = (80, 80, 80)


@dataclass
class Leaf:
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    sharpness: float

    @property
    def area(self) -> int:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y1:self.y2, self.x1:self.x2]


def laplacian_variance(image: np.ndarray) -> float:
    """Sharpness score: variance of the Laplacian. Low values mean blur."""
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


def detect_leaves(model, frame: np.ndarray, conf: float = 0.65, imgsz: int = 320,
                  device=None) -> List[Leaf]:
    """Detect leaves in one frame, sorted by box area (largest first)."""
    height, width = frame.shape[:2]
    result = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    leaves = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(x2, width), min(y2, height)
        if x2 - x1 <= 1 or y2 - y1 <= 1:
            continue
        leaves.append(Leaf(x1, y1, x2, y2, float(box.conf[0]),
                           laplacian_variance(frame[y1:y2, x1:x2])))
    return sorted(leaves, key=lambda leaf: leaf.area, reverse=True)


def draw_leaves(frame: np.ndarray, leaves: List[Leaf], top_k: int, sharp_threshold: float,
                caption: List[str]) -> np.ndarray:
    """Overlay: Top-K leaves in bright colours, blurry leaves in grey, the rest in red."""
    canvas = frame.copy()
    for rank, leaf in enumerate(leaves):
        if rank < top_k:
            color = TOP_COLORS[rank % len(TOP_COLORS)]
            label = f"TOP{rank + 1} {leaf.conf:.2f} lap:{int(leaf.sharpness)}"
            origin = (leaf.x1, max(40, leaf.y1 - 10))
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6)
            cv2.putText(canvas, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        else:
            color = BLURRY_COLOR if leaf.sharpness < sharp_threshold else OTHER_COLOR
        cv2.rectangle(canvas, (leaf.x1, leaf.y1), (leaf.x2, leaf.y2), color, 5)
    for i, text in enumerate(caption):
        origin = (15, 50 + 48 * i)
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 6)
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    return canvas
