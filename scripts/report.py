"""Create a short Markdown report from the benchmark outputs."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from src.models.factory import KEYPOINT_MODELS, RAW_MODELS


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    results = Path(config["paths"]["results"])

    with (results / "leaderboard.csv").open("r", encoding="utf-8") as handle:
        leaderboard = list(csv.DictReader(handle))

    lines = [
        "# Hasil Perbandingan BISINDO",
        "",
        "Nilai berikut adalah rata-rata dari tiga putaran jarak kamera dan tiga nilai pengacak.",
        "",
        "| Model | Cabang | Akurasi | Macro-F1 | Parameter |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in leaderboard:
        lines.append(
            f"| {row['model']} | {row['branch']} | "
            f"{float(row['accuracy_mean']):.4f} ± {float(row['accuracy_std']):.4f} | "
            f"{float(row['macro_f1_mean']):.4f} ± {float(row['macro_f1_std']):.4f} | "
            f"{int(row['parameters']):,} |"
        )

    best = {}
    for branch, names in (("raw", RAW_MODELS), ("keypoint", KEYPOINT_MODELS)):
        candidates = [row for row in leaderboard if row["branch"] == branch]
        if candidates:
            best[branch] = candidates[0]["model"]

    lines.extend(["", "## Model terbaik per cabang", ""])
    for branch, name in best.items():
        lines.append(f"- {branch}: {name}")

    for branch, name in best.items():
        matrices = []
        for path in (results / name).glob("*/seed_*/summary.json"):
            with path.open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            matrices.append(np.array(summary["test"]["confusion_matrix"], dtype=np.int64))
        if not matrices:
            continue
        total = np.sum(matrices, axis=0)
        target = results / f"confusion_{name}.csv"
        with target.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dari\\ke"] + config["classes"])
            for kelas, row in zip(config["classes"], total):
                writer.writerow([kelas] + row.tolist())
        lines.extend(["", f"### Matriks kebingungan {name}", "", f"`results/confusion_{name}.csv`"])

    fusion_path = results / "fusion.json"
    if fusion_path.exists():
        with fusion_path.open("r", encoding="utf-8") as handle:
            fusion = json.load(handle)
        lines.extend(["", "## Penggabungan model", ""])
        lines.append(
            f"- Model raw: {fusion['raw_model']}, model keypoint: {fusion['keypoint_model']}"
        )
        for fold in fusion["folds"]:
            lines.append(
                f"- {fold['fold']}: bobot raw {fold['weight_raw']:.2f}, "
                f"akurasi gabungan {fold['fused']['accuracy']:.4f}, "
                f"raw {fold['raw_only']['accuracy']:.4f}, "
                f"keypoint {fold['keypoint_only']['accuracy']:.4f}"
            )

    output = results / "laporan_ringkas.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report written to {output}")


if __name__ == "__main__":
    main()
