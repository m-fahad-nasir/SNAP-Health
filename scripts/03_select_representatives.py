"""
Step 3 - Representative leaf selection.

Embeds the Top-K crops of each canopy level, clusters them with DBSCAN and keeps
the sharpest crop of each cluster, at most 10 per level (about 30 per plant):

    outputs/representatives/Plant_A/{Low,Mid,High}/*.jpg
    outputs/representatives/Plant_A/clusters.csv
    outputs/representatives/Plant_A/cluster_map.png

Example
-------
python scripts/03_select_representatives.py
python scripts/03_select_representatives.py --per-level 5 --min-sharpness 40
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snap_health.representatives import LeafEmbedder, select_level  # noqa: E402
from snap_health.video import LEVELS  # noqa: E402

COLORS = {"Low": "#4caf50", "Mid": "#2196f3", "High": "#ff7043"}


def plot_clusters(records: list, title: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, level in zip(axes, LEVELS):
        points = [r for r in records if r["level"] == level]
        reps = [r for r in points if r["representative"]]
        rest = [r for r in points if not r["representative"]]
        ax.scatter([r["pca_x"] for r in rest], [r["pca_y"] for r in rest], s=28, alpha=0.3,
                   c=COLORS[level], label="Crops")
        ax.scatter([r["pca_x"] for r in reps], [r["pca_y"] for r in reps], s=110, c=COLORS[level],
                   edgecolors="#e3b341", linewidths=2, label="Representatives")
        clusters = len({r["cluster_id"] for r in points})
        ax.set_title(f"{level} canopy\n{len(points)} crops, {clusters} clusters, {len(reps)} representatives")
        ax.set_xlabel("PCA 1")
        ax.set_ylabel("PCA 2")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaves", default="outputs/leaves", help="output folder of step 2")
    ap.add_argument("--out", default="outputs/representatives")
    ap.add_argument("--per-level", type=int, default=10, help="representatives per canopy level (default: 10)")
    ap.add_argument("--eps", type=float, help="DBSCAN radius in cosine distance (default: tuned per level)")
    ap.add_argument("--min-samples", type=int, default=2, help="DBSCAN MinPts (default: 2)")
    ap.add_argument("--min-sharpness", type=float, default=0.0,
                    help="drop crops below this Laplacian variance before clustering "
                         "(default: 0, crops are only ranked by sharpness)")
    args = ap.parse_args()

    plants = sorted(p for p in Path(args.leaves).glob("*") if p.is_dir())
    if not plants:
        sys.exit(f"No plant folders in {args.leaves}. Run step 2 first.")
    embed = LeafEmbedder()
    for plant in plants:
        out = Path(args.out) / plant.name
        records = []
        for level in LEVELS:
            found = select_level(sorted((plant / level).glob("*.jpg")), embed, args.per_level,
                                 args.eps, args.min_samples, args.min_sharpness)
            (out / level).mkdir(parents=True, exist_ok=True)
            for old in (out / level).glob("frame_*.jpg"):  # selection of an earlier run
                old.unlink()
            for record in found:
                if record["representative"]:
                    shutil.copy2(plant / level / record["filename"], out / level)
                records.append({"level": level, **record})
        if not records:
            print(f"{plant.name}: no crops left, lower --min-sharpness")
            continue
        with open(out / "clusters.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        plot_clusters(records, f"{plant.name.replace('_', ' ')}: leaf embedding clusters", out / "cluster_map.png")
        clusters = len({(r["level"], r["cluster_id"]) for r in records})
        print(f"{plant.name}: {len(records)} crops, {clusters} clusters, "
              f"{sum(r['representative'] for r in records)} representatives -> {out}")


if __name__ == "__main__":
    main()
