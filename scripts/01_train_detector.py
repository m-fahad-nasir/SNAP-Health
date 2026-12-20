"""
Step 1 - Train the leaf detector.

Trains an Ultralytics model on the leaf bounding boxes and reports precision,
recall, mAP@50 and mAP@50-95 on the validation split. Skip this step if you use
the released weights.

Example
-------
python scripts/01_train_detector.py
python scripts/01_train_detector.py --model yolo11m.pt --name yolo11m_leaf
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/yolo.yaml")
    ap.add_argument("--model", help="override the checkpoint in the config")
    ap.add_argument("--name", help="override the run name in the config")
    args = ap.parse_args()

    from ultralytics import RTDETR, YOLO

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    cfg.update({k: v for k, v in (("model", args.model), ("name", args.name)) if v})
    cfg["project"] = os.path.abspath(cfg["project"])  # keep Ultralytics from adding runs/detect
    checkpoint = cfg.pop("model")
    model = (RTDETR if "rtdetr" in checkpoint.lower() else YOLO)(checkpoint)
    model.train(**cfg)

    box = model.val(data=cfg["data"], imgsz=cfg["imgsz"], device=cfg["device"],
                    project=cfg["project"], name=f"{cfg['name']}_val").box
    summary = {"mAP50": float(box.map50), "mAP50-95": float(box.map),
               "precision": float(box.mp), "recall": float(box.mr)}
    out = Path(model.trainer.save_dir) / "val_metrics.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Weights: {out.parent / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
