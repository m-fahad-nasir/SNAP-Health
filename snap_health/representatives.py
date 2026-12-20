"""Representative leaf selection with embeddings and DBSCAN (manuscript Section 3.3).

Crops of one canopy level are embedded with an ImageNet MobileNetV3-Small and
clustered with DBSCAN on cosine distance. Each cluster holds repeated views of
similar leaves, and its sharpest crop is the representative.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA

from .detection import laplacian_variance

EPS_GRID = (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.28, 0.35)


class LeafEmbedder:
    """L2-normalised 576-dimensional MobileNetV3-Small features."""

    def __init__(self):
        import torch
        import torchvision.models as tvm
        import torchvision.transforms as T

        self._torch = torch
        self._net = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
        self._net.classifier = torch.nn.Identity()
        self._net.eval()
        self._transform = T.Compose([
            T.ToPILImage(), T.Resize((128, 128)), T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        tensor = self._transform(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        with self._torch.no_grad():
            vector = self._net(tensor).squeeze().numpy()
        return vector / (np.linalg.norm(vector) + 1e-8)


def _dbscan(embeddings: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    return DBSCAN(eps=eps, min_samples=min_samples, metric="cosine").fit(embeddings).labels_


def tune_eps(embeddings: np.ndarray, target: int, min_samples: int = 2) -> float:
    """The eps whose number of dense clusters is closest to the target."""
    def gap(eps: float) -> int:
        labels = _dbscan(embeddings, eps, min_samples)
        return abs(len(set(labels) - {-1}) - target)
    return min(EPS_GRID, key=gap)


def cluster(embeddings: np.ndarray, eps: float, min_samples: int = 2) -> np.ndarray:
    """DBSCAN labels, with every noise point kept as its own single-leaf cluster."""
    labels = _dbscan(embeddings, eps, min_samples).copy()
    next_label = labels.max() + 1
    for i in np.flatnonzero(labels == -1):
        labels[i] = next_label
        next_label += 1
    return labels


def pick_representatives(labels: np.ndarray, sharpness: np.ndarray, target: int) -> List[int]:
    """Sharpest crop of every cluster; at most ``target`` of them, sharpest first."""
    best: dict = {}
    for i, label in enumerate(labels):
        if label not in best or sharpness[i] > sharpness[best[label]]:
            best[label] = i
    return sorted(best.values(), key=lambda i: sharpness[i], reverse=True)[:target]


def select_level(image_paths: List[Path], embed, target: int = 10, eps: Optional[float] = None,
                 min_samples: int = 2, min_sharpness: float = 0.0) -> List[dict]:
    """Cluster the crops of one canopy level. Returns one record per clustered crop."""
    paths, embeddings, sharpness = [], [], []
    for path in image_paths:
        image = cv2.imread(str(path))
        if image is None:
            continue
        score = laplacian_variance(image)
        if score < min_sharpness:
            continue
        paths.append(path)
        sharpness.append(score)
        embeddings.append(embed(image))
    if not paths:
        return []

    matrix, sharp = np.array(embeddings), np.array(sharpness)
    chosen = tune_eps(matrix, target, min_samples) if eps is None else eps
    labels = cluster(matrix, chosen, min_samples)
    representatives = set(pick_representatives(labels, sharp, target))
    coords = PCA(n_components=2).fit_transform(matrix) if len(paths) > 2 else np.zeros((len(paths), 2))
    return [{
        "filename": path.name,
        "cluster_id": int(labels[i]),
        "sharpness": round(float(sharp[i]), 1),
        "representative": i in representatives,
        "eps": chosen,
        "pca_x": round(float(coords[i, 0]), 4),
        "pca_y": round(float(coords[i, 1]), 4),
    } for i, path in enumerate(paths)]
