"""Evaluation metrics used by every model in the benchmark."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix


def compute_metrics(labels: np.ndarray, predictions: np.ndarray, num_classes: int) -> dict:
    accuracy = float((labels == predictions).mean())
    macro_f1 = float(
        f1_score(labels, predictions, labels=range(num_classes), average="macro", zero_division=0)
    )
    matrix = confusion_matrix(labels, predictions, labels=range(num_classes))
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": matrix.tolist(),
        "correct": int((labels == predictions).sum()),
        "total": int(len(labels)),
    }
