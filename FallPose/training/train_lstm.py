"""Train a sequence model using train data and select it using validation metrics.

The original weighted-cross-entropy / validation-F1 path is unchanged by
default.  Extended flags add controlled feature, structure, loss, window and
attention variants for the comparison and ablation experiments.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as functional
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
if str(OUTPUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUTPUT_ROOT))

from models import create_sequence_model
from training.training_utils import (
    binary_metrics,
    fit_standardizer,
    load_window_file,
    make_dataset,
    probability_metrics,
    save_json,
    set_random_seed,
    standardize,
)

STRUCTURAL_FLAGS = {
    "bidirectional",
    "use_attention",
    "attention_type",
    "attention_size",
    "attention_heads",
    "use_final_state",
    "use_layer_norm",
}


def class_weights(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=2).astype(np.float32)
    weights = len(labels) / (2.0 * np.maximum(counts, 1.0))
    return torch.from_numpy(weights)


class FocalLoss(nn.Module):
    """Binary focal loss with optional per-class alpha and sample weights."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("alpha", alpha)
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probabilities = functional.log_softmax(logits, dim=1)
        probabilities = log_probabilities.exp()
        one_hot = functional.one_hot(targets, num_classes=logits.size(1)).float()
        probability_target = (probabilities * one_hot).sum(dim=1)
        log_probability_target = (log_probabilities * one_hot).sum(dim=1)
        loss = -((1.0 - probability_target).pow(self.gamma) * log_probability_target)
        if self.alpha is not None:
            loss = loss * self.alpha[targets]
        if self.weight is not None:
            loss = loss * self.weight[targets]
        return loss.mean()


def build_criterion(config: dict, train_y: np.ndarray, device: torch.device) -> Tuple[nn.Module, List[float]]:
    weights = class_weights(train_y)
    loss_type = str(config.get("loss_type", "weighted_ce")).lower()
    if loss_type == "weighted_ce":
        criterion: nn.Module = nn.CrossEntropyLoss(weight=weights.to(device))
        return criterion, weights.tolist()
    if loss_type == "ce":
        return nn.CrossEntropyLoss(), [1.0, 1.0]
    if loss_type == "focal":
        alpha_config = config.get("focal_alpha")
        alpha = torch.tensor(alpha_config, dtype=torch.float32) if alpha_config else None
        use_weight = bool(config.get("focal_use_class_weight", False))
        criterion = FocalLoss(
            weight=weights if use_weight else None,
            gamma=float(config.get("focal_gamma", 2.0)),
            alpha=alpha,
        )
        return criterion.to(device), weights.tolist()
    raise ValueError(f"Unsupported loss_type: {loss_type}")


def feature_groups(names: Sequence[str]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {
        "pose": [
            index for index, name in enumerate(names)
            if name.startswith("pose_") and name != "pose_valid"
        ],
        "valid": [index for index, name in enumerate(names) if name == "pose_valid"],
        "geometry": [
            index for index, name in enumerate(names)
            if name not in {"pose_valid"} and not name.startswith("pose_")
            and not name.endswith("_velocity_x") and not name.endswith("_velocity_y")
            and not name.endswith("_acceleration_x") and not name.endswith("_acceleration_y")
        ],
        "motion": [
            index for index, name in enumerate(names)
            if name.endswith(("_velocity_x", "_velocity_y", "_acceleration_x", "_acceleration_y"))
        ],
    }
    return groups


def select_feature_indices(
    names: Sequence[str],
    feature_set: str,
    drop_features: Sequence[str],
    feature_end: int | None,
) -> List[int]:
    groups = feature_groups(names)
    if feature_end is not None:
        indices = list(range(int(feature_end)))
    elif feature_set == "full":
        indices = list(range(len(names)))
    elif feature_set == "pose":
        indices = groups["pose"] + groups["valid"]
    elif feature_set == "pose_geometry":
        indices = groups["pose"] + groups["valid"] + groups["geometry"]
    elif feature_set == "no_motion":
        indices = groups["pose"] + groups["valid"] + groups["geometry"]
    elif feature_set == "no_geometry":
        indices = groups["pose"] + groups["valid"] + groups["motion"]
    elif feature_set == "pose_motion":
        indices = groups["pose"] + groups["valid"] + groups["motion"]
    else:
        raise ValueError(f"Unsupported feature_set: {feature_set}")
    dropped = {name.strip() for name in drop_features if name.strip()}
    for name in dropped:
        if name not in groups:
            raise ValueError(f"Unknown feature group: {name}")
        indices = [index for index in indices if index not in set(groups[name])]
    if not indices:
        raise ValueError("No feature columns selected")
    return indices


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: AdamW | None = None,
    gradient_clip_norm: float = 5.0,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    sample_count = 0
    predictions: List[np.ndarray] = []
    probabilities: List[np.ndarray] = []
    targets: List[np.ndarray] = []

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
        batch_size = labels.size(0)
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
        predictions.append(logits.argmax(dim=1).detach().cpu().numpy())
        probabilities.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
        targets.append(labels.detach().cpu().numpy())

    return (
        loss_sum / max(sample_count, 1),
        np.concatenate(targets),
        np.concatenate(predictions),
        np.concatenate(probabilities),
    )


def selection_value(metrics: Dict[str, object], metric: str) -> float:
    if metric == "f1":
        return float(metrics["f1"])
    if metric == "pr_auc":
        return float(metrics["pr_auc"])
    if metric == "recall":
        return float(metrics["recall"])
    raise ValueError(f"Unsupported selection metric: {metric}")


def write_history(path: Path, history: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def plot_history(path: Path, history: List[Dict[str, object]]) -> None:
    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_recall"] for row in history], label="Recall")
    axes[1].plot(epochs, [row["val_f1"] for row in history], label="F1")
    axes[1].plot(epochs, [row["val_pr_auc"] for row in history], label="PR-AUC")
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def boolean_argument(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=OUTPUT_ROOT / "configs" / "lstm_baseline.json",
    )
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--feature-end",
        type=int,
        default=None,
        help="Legacy ablation: use the first N feature columns.",
    )
    parser.add_argument("--run-name", default="lstm_baseline")
    parser.add_argument(
        "--window-root",
        type=Path,
        default=None,
        help="Directory containing *_windows.npz; defaults to output/temporal_windows.",
    )
    parser.add_argument(
        "--feature-set",
        choices=("full", "pose", "pose_geometry", "no_motion", "no_geometry", "pose_motion"),
        default="full",
    )
    parser.add_argument(
        "--drop-features",
        nargs="*",
        default=(),
        help="Feature groups to remove: pose valid geometry motion.",
    )
    parser.add_argument(
        "--loss",
        choices=("weighted_ce", "ce", "focal"),
        default=None,
        help="Override loss_type from the config file.",
    )
    parser.add_argument("--focal-gamma", type=float, default=None)
    parser.add_argument(
        "--focal-alpha",
        default=None,
        help="Comma-separated alpha for [normal, fall], e.g. 0.25,0.75.",
    )
    parser.add_argument("--focal-use-class-weight", action="store_true")
    parser.add_argument(
        "--selection-metric",
        choices=("f1", "pr_auc", "recall"),
        default=None,
        help="Validation-only model selection metric; defaults to f1.",
    )
    parser.add_argument("--bidirectional", type=boolean_argument, default=None)
    parser.add_argument("--use-attention", type=boolean_argument, default=None)
    parser.add_argument(
        "--attention-type", choices=("additive", "multihead"), default=None
    )
    parser.add_argument("--attention-size", type=int, default=None)
    parser.add_argument("--attention-heads", type=int, default=None)
    parser.add_argument("--use-final-state", type=boolean_argument, default=None)
    parser.add_argument("--use-layer-norm", type=boolean_argument, default=None)
    return parser.parse_args()


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> None:
    if args.max_epochs is not None:
        config["max_epochs"] = args.max_epochs
    if args.seed is not None:
        config["random_seed"] = args.seed
    if args.loss is not None:
        config["loss_type"] = args.loss
    if args.focal_gamma is not None:
        config["focal_gamma"] = args.focal_gamma
    if args.focal_alpha is not None:
        values = [float(part) for part in args.focal_alpha.split(",")]
        if len(values) != 2:
            raise ValueError("--focal-alpha needs two comma-separated values")
        config["focal_alpha"] = values
    if args.focal_use_class_weight:
        config["focal_use_class_weight"] = True
    if args.selection_metric is not None:
        config["selection_metric"] = args.selection_metric

    structural_values = {
        "bidirectional": args.bidirectional,
        "use_attention": args.use_attention,
        "attention_type": args.attention_type,
        "attention_size": args.attention_size,
        "attention_heads": args.attention_heads,
        "use_final_state": args.use_final_state,
        "use_layer_norm": args.use_layer_norm,
    }
    changed = {key: value for key, value in structural_values.items() if value is not None}
    if changed:
        # A structural ablation always goes through the same configurable network.
        config["model_name"] = "sequence"
        config.update(changed)


def resolve_window_root(args: argparse.Namespace) -> Path:
    if args.window_root is None:
        return OUTPUT_ROOT / "temporal_windows"
    return args.window_root if args.window_root.is_absolute() else OUTPUT_ROOT / args.window_root


def main() -> int:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    apply_cli_overrides(config, args)

    window_root = resolve_window_root(args)
    window_names = json.loads((window_root / "feature_names.json").read_text(encoding="utf-8"))
    feature_indices = select_feature_indices(
        window_names, args.feature_set, args.drop_features, args.feature_end
    )
    try:
        config["window_root"] = window_root.relative_to(OUTPUT_ROOT).as_posix()
    except ValueError:
        config["window_root"] = window_root.as_posix()
    config["window_size"] = None  # filled from the actual tensor below
    config["feature_set"] = args.feature_set
    config["drop_features"] = list(args.drop_features)
    config["feature_indices"] = feature_indices
    if args.feature_end is not None:
        config["feature_end"] = args.feature_end

    set_random_seed(int(config["random_seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_x, train_y, _ = load_window_file(window_root / "train_windows.npz")
    val_x, val_y, _ = load_window_file(window_root / "val_windows.npz")
    # Fancy indexing with an identity permutation changes NumPy's summation
    # order and therefore changes float32 standardizer values by ~1e-4.
    # Skip the copy for the full feature set to keep historical runs identical.
    if feature_indices != list(range(train_x.shape[2])):
        train_x = train_x[:, :, feature_indices]
        val_x = val_x[:, :, feature_indices]
    config["window_size"] = int(train_x.shape[1])
    config["input_size"] = int(train_x.shape[2])
    if train_x.shape[1] != val_x.shape[1]:
        raise ValueError("Train and validation windows have different lengths")
    mean, std = fit_standardizer(train_x)
    train_x = standardize(train_x, mean, std)
    val_x = standardize(val_x, mean, std)

    generator = torch.Generator().manual_seed(int(config["random_seed"]))
    train_loader = DataLoader(
        make_dataset(train_x, train_y),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        generator=generator,
    )
    val_loader = DataLoader(
        make_dataset(val_x, val_y),
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
    )
    model = create_sequence_model(config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"model: {config['model_name']}, parameters: {parameter_count}")
    criterion, weight_values = build_criterion(config, train_y, device)
    print(f"loss: {config.get('loss_type', 'weighted_ce')}, class_weights: {weight_values}")
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    selection_metric = str(config.get("selection_metric", "f1"))

    run_dir = OUTPUT_ROOT / "experiments" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_dir / "standardizer.npz", mean=mean, std=std)
    history: List[Dict[str, object]] = []
    best_score = -1.0
    best_f1 = -1.0
    best_recall = -1.0
    best_pr_auc = -1.0
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, int(config["max_epochs"]) + 1):
        train_loss, train_true, train_pred, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer,
            float(config["gradient_clip_norm"]),
        )
        val_loss, val_true, val_pred, val_probability = run_epoch(
            model, val_loader, criterion, device
        )
        train_metrics = binary_metrics(train_true, train_pred)
        val_metrics = binary_metrics(val_true, val_pred)
        val_ranking = probability_metrics(val_true, val_probability)
        val_metrics.update(val_ranking)
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_accuracy": round(float(train_metrics["accuracy"]), 6),
                "train_recall": round(float(train_metrics["recall"]), 6),
                "train_f1": round(float(train_metrics["f1"]), 6),
                "val_accuracy": round(float(val_metrics["accuracy"]), 6),
                "val_precision": round(float(val_metrics["precision"]), 6),
                "val_recall": round(float(val_metrics["recall"]), 6),
                "val_f1": round(float(val_metrics["f1"]), 6),
                "val_roc_auc": round(float(val_metrics["roc_auc"]), 6),
                "val_pr_auc": round(float(val_metrics["pr_auc"]), 6),
            }
        )
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_recall={val_metrics['recall']:.4f} val_f1={val_metrics['f1']:.4f} "
            f"val_pr_auc={val_metrics['pr_auc']:.4f}"
        )

        current_score = selection_value(val_metrics, selection_metric)
        current_f1 = float(val_metrics["f1"])
        current_recall = float(val_metrics["recall"])
        improved = current_score > best_score + 1e-8 or (
            abs(current_score - best_score) <= 1e-8 and current_recall > best_recall
        )
        if improved:
            best_score = current_score
            best_f1, best_recall = current_f1, current_recall
            best_pr_auc = float(val_metrics["pr_auc"])
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "mean": mean,
                    "std": std,
                    "best_epoch": best_epoch,
                    "validation_metrics": val_metrics,
                },
                run_dir / f"best_{config['model_name']}.pt",
            )
        else:
            epochs_without_improvement += 1

        write_history(run_dir / "history.csv", history)
        if epochs_without_improvement >= int(config["early_stopping_patience"]):
            print(f"early_stopping: no {selection_metric} improvement for {epochs_without_improvement} epochs")
            break

    plot_history(run_dir / "training_curves.png", history)
    summary: Dict[str, object] = {
        "device": str(device),
        "best_epoch": best_epoch,
        "best_validation_f1": best_f1,
        "best_validation_recall": best_recall,
        "best_validation_pr_auc": best_pr_auc,
        "selection_metric": selection_metric,
        "epochs_completed": len(history),
        "train_samples": len(train_y),
        "validation_samples": len(val_y),
        "parameter_count": parameter_count,
        "class_weights": weight_values,
        "test_set_used": False,
        "config": config,
    }
    save_json(run_dir / "training_summary.json", summary)
    print(
        f"best_epoch: {best_epoch}, best_selection({selection_metric}): {best_score:.4f}, "
        f"best_val_f1: {best_f1:.4f}, best_val_recall: {best_recall:.4f}"
    )
    print(f"checkpoint: {run_dir / ('best_' + config['model_name'] + '.pt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
