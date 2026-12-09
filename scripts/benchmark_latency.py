"""Measure inference latency of each model on the available device."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from src.models.factory import ALL_MODELS, MODALITY, build_model


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--repeat", type=int, default=30)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(config["classes"])
    results = {}

    for name in ALL_MODELS:
        model = build_model(name, num_classes).to(device)
        model.eval()
        if MODALITY[name] == "frame":
            sample = torch.randn(
                1, config["num_frames"], 3, config["image_size"], config["image_size"]
            )
        else:
            sample = torch.randn(1, config["num_frames"], 42, 7)
        sample = sample.to(device)

        with torch.no_grad():
            for _ in range(5):
                model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            for _ in range(args.repeat):
                model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - started

        milliseconds = elapsed / args.repeat * 1000.0
        results[name] = {
            "device": str(device),
            "milliseconds_per_video": round(milliseconds, 3),
            "videos_per_second": round(1000.0 / milliseconds, 3),
        }
        print(f"{name}: {milliseconds:.2f} ms per video")

    output = Path(config["paths"]["results"]) / "latency.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Latency report written to {output}")


if __name__ == "__main__":
    main()
