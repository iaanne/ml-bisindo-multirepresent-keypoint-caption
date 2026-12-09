"""Aggregate all training summaries into a ranked leaderboard."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from src.models.factory import ALL_MODELS, KEYPOINT_MODELS, RAW_MODELS


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    results_root = Path(config["paths"]["results"])

    rows = []
    for model in ALL_MODELS:
        summaries = [
            json.load(path.open("r", encoding="utf-8"))
            for path in sorted((results_root / model).glob("*/seed_*/summary.json"))
        ]
        if not summaries:
            continue
        accuracies = np.array([s["test"]["accuracy"] for s in summaries])
        f1_scores = np.array([s["test"]["macro_f1"] for s in summaries])
        rows.append({
            "model": model,
            "branch": "raw" if model in RAW_MODELS else "keypoint",
            "runs": len(summaries),
            "accuracy_mean": float(accuracies.mean()),
            "accuracy_std": float(accuracies.std()),
            "macro_f1_mean": float(f1_scores.mean()),
            "macro_f1_std": float(f1_scores.std()),
            "parameters": summaries[0].get("parameters", ""),
        })

    rows.sort(key=lambda row: (-row["macro_f1_mean"], -row["accuracy_mean"]))
    output = results_root / "leaderboard.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Leaderboard written to {output}")
    for branch, names in (("raw", RAW_MODELS), ("keypoint", KEYPOINT_MODELS)):
        ranked = [row for row in rows if row["branch"] == branch]
        if not ranked:
            continue
        best = ranked[0]
        print(
            f"Best {branch}: {best['model']} "
            f"(accuracy {best['accuracy_mean']:.4f}, macro-F1 {best['macro_f1_mean']:.4f})"
        )


if __name__ == "__main__":
    main()
