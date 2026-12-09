"""Tune a late-fusion weight on validation data and evaluate it on the test set."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import build_dataset
from src.eval.metrics import compute_metrics
from src.models.factory import MODALITY, build_model


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_loader(config: dict, split: dict, key: str, model_name: str, batch_size: int):
    modality = MODALITY[model_name]
    root = Path.cwd()
    paths = [str(root / value) for value in split[key]]
    dataset = build_dataset(modality, paths, config, augment=False)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def load_model(config: dict, name: str, fold: str, seed: int, device: torch.device):
    num_classes = len(config["classes"])
    model = build_model(name, num_classes).to(device)
    checkpoint_path = (
        Path(config["paths"]["results"]) / name / fold / f"seed_{seed}" / "best.pth"
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_probabilities(
    model, loader: DataLoader, device: torch.device, name: str, num_classes: int
):
    probabilities = []
    labels = []
    for batch in loader:
        inputs = batch["input"].to(device)
        logits = model(inputs)
        if name == "bilstm_ctc":
            scores = F.softmax(logits.float(), dim=-1)
            scores = scores[:, :, :num_classes].sum(dim=0)
        else:
            scores = F.softmax(logits.float(), dim=-1)
        probabilities.append(scores.cpu().numpy())
        labels.extend(batch["label"].numpy().tolist())
    return np.concatenate(probabilities, axis=0), np.array(labels, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--raw-model", required=True)
    parser.add_argument("--keypoint-model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_config(Path(args.config))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(config["classes"])
    results_root = Path(config["paths"]["results"])

    all_results = []
    for fold in config["split"]["folds"]:
        fold_name = fold["name"]
        split_path = Path(config["paths"]["splits"]) / fold_name / f"seed_{args.seed}.json"
        with split_path.open("r", encoding="utf-8") as handle:
            split = json.load(handle)

        raw_model = load_model(config, args.raw_model, fold_name, args.seed, device)
        keypoint_model = load_model(
            config, args.keypoint_model, fold_name, args.seed, device
        )

        def get_probs(model, key: str, name: str):
            loader = make_loader(config, split, key, name, 8)
            return predict_probabilities(
                model, loader, device, name, num_classes
            )

        raw_val, val_labels = get_probs(raw_model, "val", args.raw_model)
        kp_val, _ = get_probs(keypoint_model, "val", args.keypoint_model)
        best_weight, best_score = 0.5, -1.0
        for weight in np.linspace(0.0, 1.0, 21):
            fused = weight * raw_val + (1.0 - weight) * kp_val
            score = compute_metrics(
                val_labels, fused.argmax(axis=1), num_classes
            )["macro_f1"]
            if score > best_score:
                best_score, best_weight = float(score), float(weight)

        raw_test, test_labels = get_probs(raw_model, "test", args.raw_model)
        kp_test, _ = get_probs(keypoint_model, "test", args.keypoint_model)
        fused_test = best_weight * raw_test + (1.0 - best_weight) * kp_test
        metrics = compute_metrics(test_labels, fused_test.argmax(axis=1), num_classes)
        raw_metrics = compute_metrics(test_labels, raw_test.argmax(axis=1), num_classes)
        kp_metrics = compute_metrics(test_labels, kp_test.argmax(axis=1), num_classes)

        result = {
            "fold": fold_name,
            "weight_raw": best_weight,
            "val_macro_f1": best_score,
            "fused": {k: v for k, v in metrics.items() if k != "confusion_matrix"},
            "raw_only": {k: v for k, v in raw_metrics.items() if k != "confusion_matrix"},
            "keypoint_only": {k: v for k, v in kp_metrics.items() if k != "confusion_matrix"},
        }
        all_results.append(result)
        print(
            f"{fold_name}: weight={best_weight:.2f} "
            f"fused acc={metrics['accuracy']:.4f} f1={metrics['macro_f1']:.4f} | "
            f"raw acc={raw_metrics['accuracy']:.4f} kp acc={kp_metrics['accuracy']:.4f}"
        )

    output = results_root / "fusion.json"
    with output.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "raw_model": args.raw_model,
                "keypoint_model": args.keypoint_model,
                "seed": args.seed,
                "folds": all_results,
            },
            handle,
            indent=2,
        )
    print(f"Fusion report written to {output}")


if __name__ == "__main__":
    main()
