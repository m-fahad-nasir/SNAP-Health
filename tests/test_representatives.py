import cv2
import numpy as np

from snap_health.detection import laplacian_variance
from snap_health.representatives import cluster, pick_representatives, select_level


def unit(*values):
    v = np.array(values, dtype=float)
    return v / np.linalg.norm(v)


def test_blur_lowers_sharpness():
    image = np.random.default_rng(0).integers(0, 255, (80, 80, 3), np.uint8)
    assert laplacian_variance(cv2.GaussianBlur(image, (9, 9), 0)) < laplacian_variance(image)


def test_noise_points_become_single_clusters():
    vectors = np.array([unit(1, 0, 0), unit(1, 0.01, 0), unit(0, 1, 0), unit(0, 0, 1)])
    labels = cluster(vectors, eps=0.05)
    assert labels[0] == labels[1]
    assert len(set(labels)) == 3 and -1 not in labels


def test_representatives_are_the_sharpest_per_cluster():
    labels, sharpness = np.array([0, 0, 1, 2]), np.array([10, 50, 30, 5])
    assert pick_representatives(labels, sharpness, target=10) == [1, 2, 3]
    assert pick_representatives(labels, sharpness, target=2) == [1, 2]


def test_select_level(tmp_path):
    rng = np.random.default_rng(1)
    paths = []
    for i in range(6):
        paths.append(tmp_path / f"leaf_{i}.png")
        cv2.imwrite(str(paths[-1]), rng.integers(0, 255, (40, 40, 3), np.uint8))

    def embed(image):
        v = image.mean(axis=2).ravel() - image.mean()
        return v / np.linalg.norm(v)

    records = select_level(paths, embed, target=4)
    assert len(records) == 6
    assert sum(r["representative"] for r in records) == 4
    assert select_level(paths, embed, min_sharpness=1e9) == []
