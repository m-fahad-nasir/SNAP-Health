"""
Step 5 - Plant health scores and VLM benchmark.

Scores every plant and compares each model with the ground truth (Table 3):

    outputs/evaluation/scorecard.csv         model ranking
    outputs/evaluation/plant_scores.csv      plant score per model
    outputs/evaluation/level_profiles.csv    canopy-level profiles and matches
    outputs/evaluation/*.png                 score differences and model agreement

Example
-------
python scripts/05_evaluate.py                                      # published VLM outputs
python scripts/05_evaluate.py --predictions outputs/vlm            # your own run
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snap_health.scoring import (evaluate_model, load_ground_truth, load_predictions,  # noqa: E402
                                 pairwise_agreement)
from snap_health.vlm import load_models  # noqa: E402

COLUMNS = [("overall", "Overall"), ("full_plant", "Full plant"), ("layer_trend", "Layer trend"),
           ("risk_handling", "Risk"), ("health_accuracy", "Health"), ("category_accuracy", "Category"),
           ("severity_accuracy", "Severity"), ("dangerous_accuracy", "Danger"), ("false_gate", "False gate")]


def write_csv(path: Path, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})


def heatmap(values: np.ndarray, xlabels: list, ylabels: list, path: Path, fmt: str, title: str,
            bar: str, **kwargs) -> None:
    fig, ax = plt.subplots(figsize=(2.6 + 0.85 * len(xlabels), 1.6 + 0.55 * len(ylabels)))
    image = ax.imshow(values, aspect="auto", **kwargs)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=35 if len(xlabels) > 5 else 0,
                  ha="right" if len(xlabels) > 5 else "center")
    ax.set_yticks(range(len(ylabels)), ylabels)
    for (y, x), value in np.ndenumerate(values):
        r, g, b, _ = image.cmap(image.norm(value))
        ax.text(x, y, format(value, fmt), ha="center", va="center", fontsize=9,
                color="black" if 0.299 * r + 0.587 * g + 0.114 * b > 0.5 else "white")
    ax.set_title(title, fontsize=11)
    fig.colorbar(image, ax=ax, label=bar)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default="results/vlm_outputs", help="folder with one subfolder per model")
    ap.add_argument("--ground-truth", default="data/ground_truth_profiles.csv")
    ap.add_argument("--out", default="outputs/evaluation")
    ap.add_argument("--healthy-category", action="store_true",
                    help="give mostly healthy canopy levels the category 'Healthy' instead of the most "
                         "frequent label among their unhealthy leaves")
    args = ap.parse_args()

    truth = load_ground_truth(Path(args.ground_truth))
    names = {k: v.get("label", k) for k, v in load_models()["models"].items()}
    folders = sorted(p for p in Path(args.predictions).glob("*") if p.is_dir() and p.name != "stage_a")
    if not folders:
        sys.exit(f"No model folders in {args.predictions}")
    models = {names.get(p.name, p.name): load_predictions(p) for p in folders}

    scorecard, plants, levels = [], [], []
    for name, predictions in models.items():
        summary, plant_rows, level_rows = evaluate_model(predictions, truth, args.healthy_category)
        scorecard.append({"model": name, **{k: summary[k] for k, _ in COLUMNS}})
        plants += [{"model": name, **r} for r in plant_rows]
        levels += [{"model": name, **r} for r in level_rows]
    scorecard.sort(key=lambda r: r["overall"], reverse=True)
    order = [r["model"] for r in scorecard]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "scorecard.csv", scorecard)
    write_csv(out / "plant_scores.csv", plants)
    write_csv(out / "level_profiles.csv", levels)

    difference = {(r["model"], r["plant"]): r["difference"] for r in plants}
    heatmap(np.array([[difference[m, p] for p in truth] for m in order]),
            [p.replace("_", " ") for p in truth], order, out / "score_difference.png", "+.1f",
            "Plant health score: VLM minus ground truth", "Score difference",
            cmap="coolwarm_r", vmin=-80, vmax=80)
    if len(models) > 1:
        pairs = pairwise_agreement({m: models[m] for m in order})
        write_csv(out / "pairwise_agreement.csv", pairs)
        matrix = np.eye(len(order))
        for r in pairs:
            i, j = order.index(r["model_1"]), order.index(r["model_2"])
            matrix[i, j] = matrix[j, i] = r["agreement"]
        heatmap(matrix, order, order, out / "model_agreement.png", ".2f",
                "Share of leaves with the same disease label", "Agreement", cmap="viridis", vmin=0, vmax=1)

    print(f"{'Model':<24}" + "".join(f"{title:>13}" for _, title in COLUMNS))
    for row in scorecard:
        print(f"{row['model']:<24}" + "".join(f"{row[k]:>13.1f}" for k, _ in COLUMNS))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
