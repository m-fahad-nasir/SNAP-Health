from pathlib import Path

import pytest

from snap_health.scoring import (classify_disease, evaluate_model, level_profile, load_ground_truth,
                                 load_predictions, parse_leaf, plant_score)

ROOT = Path(__file__).resolve().parents[1]
TRUTH = load_ground_truth(ROOT / "data" / "ground_truth_profiles.csv")

# Manuscript Table 3: overall, full plant, layer trend, risk, health, category, severity, danger
TABLE_3 = {
    "gpt-4.1": (69.1, 87.2, 61.6, 55.0, 86.7, 40.0, 80.0, 73.3),
    "gpt-5.2": (66.5, 84.2, 60.3, 51.3, 86.7, 33.3, 80.0, 73.3),
    "claude-sonnet-4-6": (44.8, 70.4, 40.0, 15.7, 80.0, 6.7, 80.0, 26.7),
    "claude-sonnet-4-0": (33.7, 48.8, 34.9, 12.7, 73.3, 6.7, 66.7, 20.0),
    "claude-haiku-4-5": (34.9, 48.6, 28.5, 27.0, 53.3, 0.0, 53.3, 60.0),
    "gemini-2.5-flash": (57.6, 79.0, 53.8, 34.0, 86.7, 40.0, 80.0, 26.7),
    "gemini-2.5-flash-lite": (66.5, 78.6, 59.7, 62.3, 80.0, 53.3, 66.7, 73.3),
    "gemini-3.1-flash-lite": (65.1, 87.2, 57.3, 45.3, 86.7, 33.3, 73.3, 60.0),
}
KEYS = ("overall", "full_plant", "layer_trend", "risk_handling", "health_accuracy", "category_accuracy",
        "severity_accuracy", "dangerous_accuracy")


def reply(health, disease="", severity="Low", passed=True):
    raw = f"Plant Health Status: {health}  \nDisease: {disease}\nSeverity: {severity}\nReasoning: spots."
    return {"filename": "x.jpg", "level": "High", "stage_a_passed": passed, "stage_b_raw": raw if passed else None}


@pytest.mark.parametrize("model", TABLE_3)
def test_reproduces_table_3(model):
    summary, _, _ = evaluate_model(load_predictions(ROOT / "results" / "vlm_outputs" / model), TRUTH)
    assert [round(summary[k], 1) for k in KEYS] == pytest.approx(TABLE_3[model], abs=0.051)


def test_ground_truth_plant_scores():
    assert {p: plant_score(levels) for p, levels in TRUTH.items()} == {
        "Plant_A": 55, "Plant_B": 77.5, "Plant_C": 100, "Plant_D": 95, "Plant_E": 77.5}


def test_parse_leaf():
    leaf = parse_leaf(reply("Not Healthy", "Early Blight (*Alternaria solani*)", "Medium"))
    assert (leaf["health"], leaf["disease"], leaf["category"], leaf["severity"]) == (
        "Not Healthy", "Early blight", "Fungal", "Medium")
    assert parse_leaf(reply("Healthy", "Uncertain"))["category"] == "Healthy"
    assert parse_leaf(reply("Healthy", passed=False))["health"] is None


def test_classify_disease():
    assert classify_disease("Tomato Mosaic Virus (ToMV)") == ("Viral disease", "Viral")
    assert classify_disease("Uncertain (possible blight)") == ("Uncertain", "Uncertain")
    assert classify_disease("Something new") == ("Uncertain", "Uncertain")


def test_mostly_healthy_level():
    leaves = [parse_leaf(reply("Healthy"))] * 9 + [parse_leaf(reply("Not Healthy", "Magnesium deficiency"))]
    assert level_profile(leaves)["category"] == "Nutrient"
    assert level_profile(leaves, healthy_category=True)["category"] == "Healthy"


def test_level_without_analysed_leaves_is_skipped():
    empty = level_profile([parse_leaf(reply("Healthy", passed=False))])
    sick = level_profile([parse_leaf(reply("Not Healthy", "Magnesium deficiency", "Medium"))])
    assert empty["false_gate"] == 100
    assert plant_score({"High": empty, "Mid": sick, "Low": sick}) == 55
    with pytest.raises(ValueError):
        plant_score({"High": empty})
