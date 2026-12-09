"""Retrain a chosen model on every selected video for deployment."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import build_dataset
from src.models.factory import MODALITY, build_model


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.model == "bilstm_ctc":
        epochs = args.epochs or 60
        lr = args.lr if args.lr is not None else 5e-3
    elif args.model in ("stark", "slgtformer"):
        epochs = args.epochs or 60
        lr = args.lr if args.lr is not None else 1e-4
    else:
        epochs = args.epochs or 30
        lr = args.lr if args.lr is not None else 1e-4
    batch_size = args.batch_size or (
        1 if args.model == "video_swin" else 4 if args.model == "r3d_18" else 8
    )

    config = load_config(Path(args.config))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    with Path(config["paths"]["manifest"]).open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["status"] == "terpilih"]
    root = Path.cwd()
    paths = [str(root / row["path"]) for row in rows]

    modality = MODALITY[args.model]
    dataset = build_dataset(modality, paths, config, augment=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    num_classes = len(config["classes"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.model, num_classes).to(device)
    criterion = (
        nn.CTCLoss(blank=num_classes, zero_infinity=True)
        if args.model == "bilstm_ctc"
        else nn.CrossEntropyLoss(label_smoothing=0.1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    output_dir = Path(config["paths"]["results"]) / "final"
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in loader:
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            if args.model == "bilstm_ctc":
                input_lengths = torch.full(
                    (inputs.size(0),), logits.shape[0], dtype=torch.long
                )
                target_lengths = torch.ones(inputs.size(0), dtype=torch.long)
                loss = criterion(logits.float(), labels, input_lengths, target_lengths)
            else:
                loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item()) * inputs.size(0)
        scheduler.step()
        print(f"[{args.model}] epoch {epoch:02d}/{epochs} loss {running / len(dataset):.4f}")

    path = output_dir / f"{args.model}.pth"
    torch.save(
        {
            "model": args.model,
            "num_classes": num_classes,
            "state_dict": model.state_dict(),
            "epochs": epochs,
            "trained_on": "all selected videos",
            "classes": config["classes"],
        },
        path,
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
