"""
Step 4 - Two-stage VLM analysis.

Stage A (GPT-4o) rejects unusable crops once for all models. Stage B assesses
health, disease and severity of the remaining leaves with every selected model:

    outputs/vlm/stage_a/Plant_A.json
    outputs/vlm/<model>/Plant_A.json

Needs API keys in .env. Interrupted runs resume where they stopped.

Example
-------
python scripts/04_run_vlm.py --models gpt-4.1
python scripts/04_run_vlm.py                        # all eight benchmark models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snap_health.vlm import ModelClient, load_models, run_stage_a, run_stage_b  # noqa: E402


def main() -> None:
    config = load_models()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leaves", default="outputs/representatives", help="output folder of step 3")
    ap.add_argument("--out", default="outputs/vlm")
    ap.add_argument("--models", nargs="+", default=config["benchmark"], choices=list(config["models"]),
                    metavar="MODEL", help=f"Stage B models: {', '.join(config['models'])}")
    ap.add_argument("--gate-model", default=config["stage_a"], choices=list(config["models"]), metavar="MODEL",
                    help=f"Stage A model (default: {config['stage_a']})")
    args = ap.parse_args()

    load_dotenv()
    plants = sorted(p for p in Path(args.leaves).glob("*") if p.is_dir())
    if not plants:
        sys.exit(f"No plant folders in {args.leaves}. Run step 3 first.")
    # All clients are created first, so a missing key stops the run before any request.
    gate_client = ModelClient(args.gate_model, config)
    clients = [ModelClient(name, config) for name in args.models]

    out, errors = Path(args.out), 0
    gates = {p.name: run_stage_a(gate_client, p, out / "stage_a" / f"{p.name}.json") for p in plants}
    for client in clients:
        for plant in plants:
            records = run_stage_b(client, plant, gates[plant.name], args.gate_model,
                                  out / client.name / f"{plant.name}.json")
            passed = sum(r["stage_a_passed"] for r in records.values())
            failed = [r for r in records.values() if r["error"]]
            errors += len(failed)
            print(f"{client.name} {plant.name}: {passed}/{len(records)} passed the gate, {len(failed)} errors")
            for r in failed:
                print(f"  {r['filename']}: {r['error']}")
    if errors:
        sys.exit(f"{errors} requests failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
