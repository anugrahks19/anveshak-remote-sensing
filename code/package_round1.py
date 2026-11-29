"""Assemble the verified Round 1 files for organizer review."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import torch

from run import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--audit-a", type=Path, required=True)
    parser.add_argument("--audit-b", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if checkpoint["stage"] != "B" or checkpoint["active"] != 40:
        raise ValueError("The Round 1 package requires the A-to-B checkpoint with 40 active labels.")
    audit_a = json.loads(args.audit_a.read_text(encoding="utf-8"))
    audit_b = json.loads(args.audit_b.read_text(encoding="utf-8"))
    with args.predictions.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = 0
        unknown = 0
        images = set()
        classes = set()
        for row in reader:
            rows += 1
            images.add(row["image_id"])
            if row["class_name"] == "unknown":
                unknown += 1
            else:
                classes.add(row["class_name"])
    base = args.checkpoint.parent
    description = {
        "architecture": "ResNet-18 GroupNorm, four-level FPN, class-agnostic dense boxes",
        "weights_initialization": "random, no pretrained parameters",
        "input_size": checkpoint["size"],
        "inference_size": checkpoint.get("inference_size", checkpoint["size"]),
        "base_train_steps": checkpoint["steps"],
        "training_seed": checkpoint["seed"],
        "quality_refinement": bool(checkpoint.get("refined_training")),
        "class_slots": 50,
        "active_classes": checkpoint["active"],
        "inference_batch": args.batch,
        "checkpoint_sha256": file_hash(args.checkpoint),
        "predictions_sha256": file_hash(args.predictions),
        "prediction_rows": rows,
        "unknown_rows": unknown,
        "tiles_with_predictions": len(images),
        "known_classes_emitted": len(classes),
        "enrollment": checkpoint["enrollment_history"],
        "policy": checkpoint["policy"],
        "policy_calibration": checkpoint.get("policy_calibration"),
    }
    (base / "config.json").write_text(json.dumps(description, indent=2) + "\n", encoding="utf-8")
    (base / "development_metrics.json").write_text(json.dumps(
        {"set_a_checkpoint": audit_a, "round_1_checkpoint": audit_b}, indent=2
    ) + "\n", encoding="utf-8")
    src = Path(__file__).resolve().parent
    code = base / "code"
    code.mkdir(exist_ok=True)
    for name in ("detector.py", "train.py", "run.py", "views.py", "quality_probe.py", "round1.ps1",
                 "package_round1.py", "sample.py",
                 "README.md", "requirements.txt"):
        shutil.copy2(src / name, code / name)
    print(f"Prepared {base.resolve()} | {rows} rows | {unknown} unknown | {len(classes)} known IDs", flush=True)


if __name__ == "__main__":
    main()
