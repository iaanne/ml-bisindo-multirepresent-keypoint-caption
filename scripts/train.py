"""Train one model on one fold and one seed, then evaluate on the held-out set."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import build_dataset
from src.eval.metrics import compute_metrics
from src.models.factory import MODALITY, build_model


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(config: dict, split: dict, model_name: str, batch_size: int):
    modality = MODALITY[model_name]
    root = Path.cwd()

    def paths(key: str) -> list[str]:
        return [str(root / value) for value in split[key]]

    train_ds = build_dataset(modality, paths("train"), config, augment=True)
    val_ds = build_dataset(modality, paths("val"), config, augment=False)
    test_ds = build_dataset(modality, paths("test"), config, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)
    return train_loader, val_loader, test_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    model_name: str,
    num_classes: int,
    training: bool,
) -> dict:
    model.train(training)
    total_loss = 0.0
    labels_all = []
    preds_all = []

    context = torch.enable_grad() if training else torch.no_grad()
    amp_enabled = device.type == "cuda" and model_name != "bilstm_ctc"
    autocast = torch.autocast(
        device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled
    )
    with context, autocast:
        for batch in loader:
            inputs = batch["input"].to(device)
            labels = batch["label"].to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            if model_name == "bilstm_ctc":
                length = logits.shape[0]
                input_lengths = torch.full((inputs.size(0),), length, dtype=torch.long)
                target_lengths = torch.ones(inputs.size(0), dtype=torch.long)
                loss = criterion(
                    logits.float(), labels, input_lengths, target_lengths
                )
                predictions = model.predict(inputs)
            else:
                loss = criterion(logits, labels)
                predictions = logits.argmax(dim=-1)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            total_loss += float(loss.item()) * inputs.size(0)
            labels_all.extend(labels.cpu().numpy().tolist())
            preds_all.extend(predictions.cpu().numpy().tolist())

    labels_array = np.array(labels_all, dtype=np.int64)
    preds_array = np.array(preds_all, dtype=np.int64)
    if len(labels_array) == 0:
        return {"loss": 0.0, "accuracy": 0.0, "macro_f1": 0.0}
    metrics = compute_metrics(labels_array, preds_array, num_classes)
    metrics["loss"] = total_loss / max(len(labels_array), 1)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    split_path = Path(config["paths"]["splits"]) / args.fold / f"seed_{args.seed}.json"
    with split_path.open("r", encoding="utf-8") as handle:
        split = json.load(handle)

    train_loader, val_loader, test_loader = make_loaders(
        config, split, args.model, args.batch_size
    )
    num_classes = len(config["classes"])
    model = build_model(args.model, num_classes).to(device)
    criterion = (
        nn.CTCLoss(blank=num_classes, zero_infinity=True)
        if args.model == "bilstm_ctc"
        else nn.CrossEntropyLoss(label_smoothing=0.1)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    output_dir = (
        Path(config["paths"]["results"]) / args.model / args.fold / f"seed_{args.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device,
            args.model, num_classes, True,
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, optimizer, device,
            args.model, num_classes, False,
        )
        scheduler.step()
        score = val_metrics["macro_f1"]
        history.append({
            "epoch": epoch,
            "train": {k: v for k, v in train_metrics.items() if k != "confusion_matrix"},
            "val": {k: v for k, v in val_metrics.items() if k != "confusion_matrix"},
        })
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "model": args.model,
                    "num_classes": num_classes,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_macro_f1": score,
                },
                output_dir / "best.pth",
            )
        print(
            f"[{args.model} {args.fold} seed {args.seed}] "
            f"epoch {epoch:02d}/{args.epochs} "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.4f} "
            f"f1 {score:.4f} ({time.time() - started:.1f}s)",
            flush=True,
        )

    checkpoint = torch.load(output_dir / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = run_epoch(
        model, test_loader, criterion, optimizer, device,
        args.model, num_classes, False,
    )
    summary = {
        "model": args.model,
        "fold": args.fold,
        "seed": args.seed,
        "best_epoch": checkpoint["epoch"],
        "val_macro_f1": best_score,
        "parameters": sum(p.numel() for p in model.parameters()),
        "test": test_metrics,
        "history": history,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(
        f"TEST {args.model} {args.fold} seed {args.seed}: "
        f"acc {test_metrics['accuracy']:.4f} f1 {test_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
