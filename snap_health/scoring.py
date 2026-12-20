"""
Plant health scoring and VLM evaluation (manuscript Section 5, supplement A.2.4).

Leaf replies are parsed, reduced to one profile per canopy level, and turned
into a plant health score:

    plant score = 100 - sum over levels of (level weight x disease penalty)

A model is compared with the ground truth on three levels:

    Level 1  full plant agreement   100 - 2 |score - GT score|
    Level 2  layer trend            health 30, category 25, disease 15, severity 15, danger 15
    Level 3  disease/risk handling  0.55 category accuracy + 0.45 danger accuracy
    Overall  0.40 L1 + 0.35 L2 + 0.25 L3 - 0.15 weighted false-gate rate
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional

LEVEL_WEIGHTS = {"High": 0.5, "Mid": 0.3, "Low": 0.2}
DANGEROUS = {"Fungal", "Bacterial", "Viral"}

LAYER_POINTS = {"health": 30, "category": 25, "disease": 15, "severity": 15, "dangerous": 15}
OVERALL_WEIGHTS = {"full_plant": 0.40, "layer_trend": 0.35, "risk_handling": 0.25}
RISK_WEIGHTS = {"category": 0.55, "dangerous": 0.45}
FALSE_GATE_PENALTY = 0.15
PLANT_DIFFERENCE_FACTOR = 2

# Penalty per disease category and severity. The benchmark contains no level with
# a dominant severity of High, no Bacterial/Low level and no Abiotic/Medium level;
# those entries continue the same steps and can be adjusted.
PENALTIES = {
    "Nutrient":  {"Low": 25, "Medium": 45, "High": 65},
    "Fungal":    {"Low": 40, "Medium": 60, "High": 80},
    "Bacterial": {"Low": 45, "Medium": 65, "High": 85},
    "Viral":     {"Low": 55, "Medium": 75, "High": 95},
    "Pest":      {"Low": 25, "Medium": 45, "High": 65},
    "Abiotic":   {"Low": 10, "Medium": 30, "High": 50},
    "Other":     {"Low": 30, "Medium": 45, "High": 60},
    "Uncertain": {"Low": 30, "Medium": 45, "High": 60},
}

# (disease name, category, keywords). The first rule with a matching keyword wins.
DISEASE_RULES = [
    ("Early blight", "Fungal", ["early blight", "alternaria"]),
    ("Late blight", "Fungal", ["late blight", "phytophthora"]),
    ("Septoria leaf spot", "Fungal", ["septoria"]),
    ("Leaf mold", "Fungal", ["leaf mold", "passalora", "cladosporium"]),
    ("Powdery mildew", "Other", ["powdery mildew"]),
    ("Downy mildew", "Other", ["downy mildew", "peronospora"]),
    ("Viral disease", "Viral", ["mosaic", "tomv", "cmv", "virus", "viral infection", "yellow leaf curl", "tylcv"]),
    ("Magnesium deficiency", "Nutrient", ["magnesium"]),
    ("Phosphorus deficiency", "Nutrient", ["phosphorus"]),
    ("Nitrogen deficiency", "Nutrient", ["nitrogen"]),
    ("Potassium deficiency", "Nutrient", ["potassium", "calcium"]),
    ("General nutrient deficiency", "Nutrient", ["deficiency", "chlorosis"]),
    ("Bacterial disease", "Bacterial", ["bacterial spot", "bacterial speck", "pseudomonas", "xanthomonas"]),
    ("Pest damage", "Pest", ["mite", "insect", "thrip", "whitefly", "miner", "pest"]),
    ("Abiotic/mechanical injury", "Abiotic", ["physical damage", "mechanical", "chewing", "edge nibbling",
                                              "feeding", "tip burn", "scorch", "abiotic", "water stress"]),
]


# =============================================================================
# Leaf level: parse one VLM reply
# =============================================================================
def _field(text: str, label: str) -> str:
    m = re.search(rf"^\s*{label}\s*:\s*(.*)$", text, flags=re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else ""


def classify_disease(name: str) -> tuple:
    """Map a free-text diagnosis to (disease name, category)."""
    text = name.lower()
    if "uncertain" not in text and "unknown" not in text:
        for disease, category, keywords in DISEASE_RULES:
            if any(k in text for k in keywords):
                return disease, category
    return "Uncertain", "Uncertain"


def parse_leaf(record: dict) -> dict:
    """Structured assessment of one leaf. ``health`` is None for leaves without an analysis."""
    leaf = {"filename": record["filename"], "level": record["level"],
            "gate_passed": bool(record["stage_a_passed"]),
            "health": None, "disease": None, "category": None, "severity": None, "reasoning": ""}
    raw = record.get("stage_b_raw")
    if not raw:
        return leaf
    text = raw.replace("*", "").replace("\r", "")
    status = (_field(text, "(?:Plant )?Health Status") or text).lower()
    if re.search(r"not\s+healthy|unhealthy|diseased", status):
        leaf["health"] = "Not Healthy"
    elif "healthy" in status:
        leaf["health"] = "Healthy"
    else:
        return leaf
    severity = _field(text, "Severity").lower()
    leaf["severity"] = next((s for s in ("High", "Medium", "Low", "Uncertain") if s.lower() in severity), None)
    leaf["reasoning"] = _field(text, "Reasoning")
    if leaf["health"] == "Healthy":
        leaf["disease"] = leaf["category"] = "Healthy"
    else:
        leaf["disease"], leaf["category"] = classify_disease(_field(text, "Disease"))
    return leaf


# =============================================================================
# Canopy level and plant level
# =============================================================================
def _mode(values: Iterable[Optional[str]]) -> Optional[str]:
    """Most frequent value; ties go to the value seen first."""
    counts = Counter(v for v in values if v)
    return counts.most_common(1)[0][0] if counts else None


def level_profile(leaves: List[dict], healthy_category: bool = False) -> dict:
    """Majority profile of the leaves of one canopy level.

    Category, disease and severity are the modes over the unhealthy leaves, also
    when most leaves of the level are healthy. With ``healthy_category=True`` a
    level whose majority is healthy gets the category and disease 'Healthy'.
    """
    analysed = [x for x in leaves if x["health"]]
    unhealthy = [x for x in analysed if x["health"] == "Not Healthy"]
    health = _mode(x["health"] for x in analysed)
    certain = lambda xs: _mode(x["severity"] for x in xs if x["severity"] != "Uncertain")  # noqa: E731
    category = _mode(x["category"] for x in unhealthy) or ("Healthy" if analysed else None)
    disease = _mode(x["disease"] for x in unhealthy) or ("Healthy" if analysed else None)
    if healthy_category and health == "Healthy":
        category = disease = "Healthy"
    return {
        "health": health, "category": category, "disease": disease,
        "severity": certain(unhealthy) or certain(analysed),
        "dangerous": any(x["category"] in DANGEROUS for x in unhealthy),
        "leaves": len(leaves), "analysed": len(analysed), "unhealthy": len(unhealthy),
        "false_gate": 100 * sum(not x["gate_passed"] for x in leaves) / len(leaves) if leaves else 0.0,
    }


def plant_profiles(leaves: List[dict], healthy_category: bool = False) -> Dict[str, dict]:
    return {level: level_profile([x for x in leaves if x["level"] == level], healthy_category)
            for level in LEVEL_WEIGHTS}


def plant_score(profiles: Dict[str, dict]) -> float:
    """Plant health score from 0 to 100. Levels without an analysed leaf are skipped."""
    used = {k: p for k, p in profiles.items() if p["health"]}
    if not used:
        raise ValueError("No analysed leaves: the plant cannot be scored")
    penalty = 0.0
    for level, p in used.items():
        if p["health"] != "Healthy":
            penalty += LEVEL_WEIGHTS[level] * PENALTIES[p["category"]][p["severity"] or "Medium"]
    return round(100 - penalty / sum(LEVEL_WEIGHTS[k] for k in used), 2)


# =============================================================================
# Evaluation against the ground truth
# =============================================================================
def load_ground_truth(path: Path) -> Dict[str, Dict[str, dict]]:
    """Ground truth profiles as {plant: {level: profile}}."""
    truth: Dict[str, Dict[str, dict]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            truth.setdefault(row["plant"], {})[row["level"]] = {
                "health": row["health"], "category": row["category"], "disease": row["disease"],
                "severity": row["severity"] or None, "dangerous": row["dangerous"] == "yes"}
    return truth


def load_predictions(folder: Path) -> Dict[str, List[dict]]:
    """Parsed leaves of one model as {plant: leaves}."""
    plants = {}
    for path in sorted(Path(folder).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        plants[data["plant"]] = [parse_leaf(r) for r in data["results"]]
    return plants


def match_level(pred: dict, truth: dict) -> Dict[str, bool]:
    match = {k: pred[k] == truth[k] for k in ("health", "category", "disease", "severity", "dangerous")}
    if truth["health"] == "Healthy":  # a healthy level has no reference severity
        match["severity"] = match["health"]
    return match


def evaluate_model(predictions: Dict[str, List[dict]], truth: Dict[str, Dict[str, dict]],
                   healthy_category: bool = False) -> tuple:
    """Returns (summary, plant rows, level rows) for one model."""
    missing = sorted(set(truth) - set(predictions))
    if missing:
        raise ValueError(f"No predictions for: {', '.join(missing)}")
    plant_rows, level_rows = [], []
    for plant, reference in truth.items():
        profiles = plant_profiles(predictions[plant], healthy_category)
        score, target = plant_score(profiles), plant_score(reference)
        plant_rows.append({"plant": plant, "score": score, "gt_score": target,
                           "difference": round(score - target, 2),
                           "agreement": max(0.0, 100 - PLANT_DIFFERENCE_FACTOR * abs(score - target))})
        for level, weight in LEVEL_WEIGHTS.items():
            match = match_level(profiles[level], reference[level])
            points = sum(LAYER_POINTS[k] for k, ok in match.items() if ok)
            level_rows.append({"plant": plant, "level": level,
                               **{k: profiles[level][k] for k in LAYER_POINTS},
                               **{f"{k}_match": ok for k, ok in match.items()},
                               "points": points, "weighted_points": weight * points,
                               "weighted_false_gate": weight * profiles[level]["false_gate"]})

    n_plants, n_levels = len(plant_rows), len(level_rows)
    accuracy = {k: 100 * sum(r[f"{k}_match"] for r in level_rows) / n_levels for k in LAYER_POINTS}
    summary = {
        "full_plant": sum(r["agreement"] for r in plant_rows) / n_plants,
        "layer_trend": sum(r["weighted_points"] for r in level_rows) / n_plants,
        "risk_handling": sum(w * accuracy[k] for k, w in RISK_WEIGHTS.items()),
        "false_gate": sum(r["weighted_false_gate"] for r in level_rows) / n_plants,
    }
    summary["overall"] = (sum(w * summary[k] for k, w in OVERALL_WEIGHTS.items())
                          - FALSE_GATE_PENALTY * summary["false_gate"])
    summary.update({f"{k}_accuracy": accuracy[k] for k in ("health", "category", "severity", "dangerous")})
    return summary, plant_rows, level_rows


def pairwise_agreement(models: Dict[str, Dict[str, List[dict]]]) -> List[dict]:
    """Share of leaves given the same disease by each pair of models (leaves both analysed)."""
    labels = {m: {(plant, x["filename"]): x["disease"] for plant, leaves in plants.items()
                  for x in leaves if x["health"]} for m, plants in models.items()}
    rows = []
    for a, b in combinations(labels, 2):
        shared = labels[a].keys() & labels[b].keys()
        same = sum(labels[a][k] == labels[b][k] for k in shared)
        rows.append({"model_1": a, "model_2": b, "leaves": len(shared),
                     "agreement": same / len(shared) if shared else 0.0})
    return rows
