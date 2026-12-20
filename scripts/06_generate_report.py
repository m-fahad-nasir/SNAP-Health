"""
Step 6 - Plant health report (manuscript Section 3.5).

Combines the leaf assessments of one model into canopy-level profiles and a plant
health score, then asks an LLM to write the scouting report. The score is computed
by the scoring rules; the LLM only explains it.

    outputs/reports/Plant_A.json    score and profiles
    outputs/reports/Plant_A.md      report

Example
-------
python scripts/06_generate_report.py --predictions outputs/vlm/gpt-4.1
python scripts/06_generate_report.py --predictions results/vlm_outputs/gpt-4.1 --no-llm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snap_health.scoring import load_predictions, plant_profiles, plant_score  # noqa: E402
from snap_health.vlm import ModelClient, load_models, load_prompt  # noqa: E402


def findings(plant: str, leaves: list) -> dict:
    """Everything the report is based on."""
    profiles = plant_profiles(leaves, healthy_category=True)
    return {
        "plant": plant.replace("_", " "),
        "plant_health_score": plant_score(profiles),
        "canopy_levels": profiles,
        "leaves": [{k: x[k] for k in ("level", "health", "disease", "severity", "reasoning")}
                   for x in leaves if x["health"]],
    }


def main() -> None:
    config = load_models()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True, help="output folder of one Stage B model")
    ap.add_argument("--out", default="outputs/reports")
    ap.add_argument("--model", default=config["report"], choices=list(config["models"]), metavar="MODEL",
                    help=f"LLM that writes the report (default: {config['report']})")
    ap.add_argument("--no-llm", action="store_true", help="only save the score and the profiles")
    args = ap.parse_args()

    load_dotenv()
    plants = load_predictions(Path(args.predictions))
    if not plants:
        sys.exit(f"No result files in {args.predictions}")
    client = None if args.no_llm else ModelClient(args.model, config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for plant, leaves in plants.items():
        data = findings(plant, leaves)
        text = json.dumps(data, indent=2, ensure_ascii=False)
        (out / f"{plant}.json").write_text(text, encoding="utf-8")
        if client:
            report = client.ask(f"{load_prompt('plant_report')}\n\nFindings:\n{text}")
            (out / f"{plant}.md").write_text(
                f"# {data['plant']}: {data['plant_health_score']:g} / 100\n\n{report}\n", encoding="utf-8")
        print(f"{plant}: {data['plant_health_score']:g} / 100")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
