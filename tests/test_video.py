import cv2
import numpy as np
import pytest

from snap_health.optical_flow import motion
from snap_health.video import VideoSampler, canopy_level, plant_name


@pytest.mark.parametrize("total", [3, 54, 55, 62, 63, 71])
def test_levels_are_consecutive_thirds(total):
    levels = [canopy_level(i, total) for i in range(1, total + 1)]
    assert levels == sorted(levels, key=["Low", "Mid", "High"].index)
    counts = [levels.count(x) for x in ("Low", "Mid", "High")]
    assert max(counts) - min(counts) <= 1


def test_plant_name():
    assert plant_name("Plant A - Scan.mp4") == "Plant_A"
    assert plant_name("row 3 stem.mp4") == "row_3_stem"


def test_sampler_rate(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 64))
    for _ in range(90):
        writer.write(np.zeros((64, 64, 3), np.uint8))
    writer.release()
    sampler = VideoSampler(path, fps=2)
    assert [i for i, _ in sampler] == [1, 2, 3, 4, 5, 6]
    assert sampler.total == 6


def test_optical_flow_recovers_a_known_shift():
    noise = np.random.default_rng(0).integers(0, 255, (240, 240, 3), np.uint8)
    frame = cv2.GaussianBlur(noise, (9, 9), 0)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 6], [0, 1, -4]]), (240, 240))
    result = motion(frame, shifted)
    assert result["camera_dx"] == pytest.approx(6, abs=0.3)
    assert result["camera_dy"] == pytest.approx(-4, abs=0.3)


def test_optical_flow_handles_large_motion_in_large_frames():
    rng = np.random.default_rng(0)  # coarse and fine texture, as in a natural image
    layers = [cv2.resize(rng.random((4 * n, 3 * n, 3)), (1080, 1440), interpolation=cv2.INTER_CUBIC)
              for n in (2, 5, 12, 30, 80)]
    frame = np.clip(np.mean(layers, axis=0) * 255, 0, 255).astype(np.uint8)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, -60], [0, 1, 150]]), (1080, 1440))
    result = motion(frame, shifted)
    assert result["camera_dx"] == pytest.approx(-60, abs=3)
    assert result["camera_dy"] == pytest.approx(150, abs=3)


def test_optical_flow_without_texture():
    blank = np.zeros((64, 64, 3), np.uint8)
    assert motion(blank, blank) is None  # too few tracked points
