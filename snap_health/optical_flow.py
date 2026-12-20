"""Camera motion from sparse Lucas-Kanade optical flow.

Corners are tracked between consecutive sampled frames. The median displacement
gives the camera motion of the scan, and the displacement inside the detected
stem region gives the motion of the stem itself.
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

GREEN_LOWER = np.array([30, 40, 30], dtype=np.uint8)    # HSV
GREEN_UPPER = np.array([95, 255, 255], dtype=np.uint8)


def detect_stem(frame: np.ndarray, min_area: int = 400) -> Optional[Tuple[int, int, int, int]]:
    """Largest green region that is taller than wide, as (x, y, w, h)."""
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), GREEN_LOWER, GREEN_UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours]
    boxes = [b for b in boxes if b[2] * b[3] >= min_area and b[3] > b[2]]
    return max(boxes, key=lambda b: b[2] * b[3]) if boxes else None


def track(previous: np.ndarray, current: np.ndarray, max_corners: int = 200, window: int = 21,
          pyramid_levels: int = 4, track_size: int = 640) -> Tuple[np.ndarray, np.ndarray]:
    """Matched corner positions (old, new) between two frames, each of shape (n, 2).

    Frames sampled at a low rate are far apart, so they are tracked at a reduced
    size (longest side ``track_size``). Corners that do not return to their start
    when tracked backwards are dropped. Positions are in pixels of the input frame.
    """
    empty = np.empty((0, 2), dtype=np.float32)
    scale = min(1.0, track_size / max(previous.shape[:2]))
    gray_prev, gray_curr = (
        cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        for f in (previous, current))
    corners = cv2.goodFeaturesToTrack(gray_prev, maxCorners=max_corners, qualityLevel=0.01,
                                      minDistance=7, blockSize=7)
    if corners is None:
        return empty, empty
    options = {"winSize": (window, window), "maxLevel": pyramid_levels,
               "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)}
    moved, ok_forward, _ = cv2.calcOpticalFlowPyrLK(gray_prev, gray_curr, corners, None, **options)
    if moved is None:
        return empty, empty
    back, ok_backward, _ = cv2.calcOpticalFlowPyrLK(gray_curr, gray_prev, moved, None, **options)
    error = np.linalg.norm((back - corners).reshape(-1, 2), axis=1)
    ok = (ok_forward.ravel() == 1) & (ok_backward.ravel() == 1) & (error < 1.0)
    return corners.reshape(-1, 2)[ok] / scale, moved.reshape(-1, 2)[ok] / scale


def motion(previous: np.ndarray, current: np.ndarray, min_points: int = 8, **kwargs) -> Optional[dict]:
    """Motion metrics in pixels for one pair of frames, or None with too few tracked points."""
    old, new = track(previous, current, **kwargs)
    if len(old) < min_points:
        return None
    flow = new - old
    camera = np.median(flow, axis=0)
    stem, stem_points = camera, 0
    box = detect_stem(previous)
    if box is not None:
        x, y, w, h = box
        inside = (old[:, 0] >= x) & (old[:, 0] <= x + w) & (old[:, 1] >= y) & (old[:, 1] <= y + h)
        stem_points = int(inside.sum())
        if stem_points:
            stem = np.median(flow[inside], axis=0)
    return {
        "camera_dx": round(float(camera[0]), 3), "camera_dy": round(float(camera[1]), 3),
        "magnitude": round(float(np.hypot(*camera)), 3),
        "stem_dx": round(float(stem[0]), 3), "stem_dy": round(float(stem[1]), 3),
        "relative_dx": round(float(camera[0] - stem[0]), 3),
        "relative_dy": round(float(camera[1] - stem[1]), 3),
        "tracked_points": len(old), "stem_points": stem_points,
    }


def draw_flow(previous: np.ndarray, current: np.ndarray, max_vectors: int = 100, **kwargs) -> np.ndarray:
    """Current frame with motion vectors and the stem region."""
    canvas = current.copy()
    old, new = track(previous, current, **kwargs)
    for (x0, y0), (x1, y1) in zip(old[:max_vectors], new[:max_vectors]):
        cv2.arrowedLine(canvas, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 3, tipLength=0.3)
    box = detect_stem(previous)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 255, 255), 4)
    return canvas
