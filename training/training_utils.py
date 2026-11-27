"""Shared data, reproducibility, and metrics helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_window_file(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["x"].astype(np.float32), data["y"].astype(np.int64), data["window_ids"]


def fit_standardizer(train_x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit feature statistics on training data only to prevent leakage."""
    mean = train_x.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = train_x.std(axis=(0, 1), keepdims=True).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def standardize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    normalized = (values - mean) / std
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def make_dataset(x: np.ndarray, y: np.ndarray) -> TensorDataset:
    return TensorDataset(torch.from_numpy(x), torch.from_numpy(y))


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": matrix.tolist(),
        "support_normal": int(np.sum(y_true == 0)),
        "support_fall": int(np.sum(y_true == 1)),
    }


def probability_metrics(y_true: np.ndarray, y_probability: np.ndarray) -> Dict[str, float]:
    """Threshold-free ranking metrics for fall-detection probability.

    ROC-AUC and PR-AUC (average precision) describe how well the model ranks a
    fall above a normal window, independent of the 0.5 decision threshold.
    They are especially useful when different losses produce different
    probability calibrations.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    true = np.asarray(y_true)
    probability = np.asarray(y_probability, dtype=np.float64)
    if np.unique(true).size < 2:
        return {"roc_auc": 0.5, "pr_auc": float(np.mean(true)) if true.size else 0.0}
    return {
        "roc_auc": float(roc_auc_score(true, probability)),
        "pr_auc": float(average_precision_score(true, probability)),
    }


def save_json(path: Path, content: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(content, handle, ensure_ascii=False, indent=2)
