"""Random-forest baseline on temporally pooled sliding-window features.

This is the non-deep-learning competitor in Experiment 1 (algorithm
comparison).  A random forest cannot consume a raw [window, time, feature]
tensor directly, so each window is reduced to a fixed-length vector by
pooling every feature column over time (mean / std / min / max / final).  The
hyper-parameters are chosen on the validation split only; the test split is
evaluated exactly once after the model is frozen.

Outputs are intentionally compatible with ``compare_all_experiments.py``:
a ``training_summary.json`` (validation metrics) and a ``test_metrics.json``
(overall + per-dataset) under ``experiments/<run-name>/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
if str(OUTPUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUTPUT_ROOT))

from training.training_utils import (
    binary_metrics,
    load_window_file,
    probability_metrics,
    save_json,
)

# Time-pooling statistics.  "final" keeps the end-of-window posture, which is
# informative for a completed fall.
POOL_STATISTICS = ("mean", "std", "min", "max", "final")


def pool_windows(windows: np.ndarray) -> np.ndarray:
    """Reduce [N, T, F] to [N, F*len(POOL_STATISTICS)]."""
    pooled = [
        windows.mean(axis=1),
        windows.std(axis=1),
        windows.min(axis=1),
        windows.max(axis=1),
        windows[:, -1, :],
    ]
    return np.concatenate(pooled, axis=1).astype(np.float32)


def read_metadata(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="random_forest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-estimators", type=int, default=300,
        help="Number of trees; grid search may override via --grid.",
    )
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument(
        "--grid", action="store_true",
        help="Search a small hyper-parameter grid on validation F1.",
    )
    return parser.parse_args()


def candidate_parameters(args: argparse.Namespace) -> List[Dict[str, object]]:
    if not args.grid:
        return [
            {
                "n_estimators": args.n_estimators,
                "max_depth": args.max_depth,
                "min_samples_leaf": args.min_samples_leaf,
            }
        ]
    grid: List[Dict[str, object]] = []
    for max_depth in (8, 16, None):
        for min_samples_leaf in (1, 3, 6):
            grid.append(
                {
                    "n_estimators": args.n_estimators,
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                }
            )
    return grid


def main() -> int:
    args = parse_args()
    window_root = OUTPUT_ROOT / "temporal_windows"
    train_x, train_y, _ = load_window_file(window_root / "train_windows.npz")
    val_x, val_y, _ = load_window_file(window_root / "val_windows.npz")
    test_x, test_y, window_ids = load_window_file(window_root / "test_windows.npz")

    train_features = pool_windows(train_x)
    val_features = pool_windows(val_x)
    test_features = pool_windows(test_x)

    best_model: RandomForestClassifier | None = None
    best_params: Dict[str, object] = {}
    best_score: Tuple[float, float, float] = (-1.0, -1.0, -1.0)
    best_val_metrics: Dict[str, object] = {}
    for params in candidate_parameters(args):
        model = RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=int(args.seed),
            n_jobs=-1,
        )
        model.fit(train_features, train_y)
        val_probability = model.predict_proba(val_features)[:, 1]
        val_prediction = (val_probability >= 0.5).astype(np.int64)
        metrics = binary_metrics(val_y, val_prediction)
        metrics.update(probability_metrics(val_y, val_probability))
        score = (
            float(metrics["f1"]),
            float(metrics["recall"]),
            float(metrics["pr_auc"]),
        )
        if score > best_score:
            best_score = score
            best_model = model
            best_params = params
            best_val_metrics = metrics

    assert best_model is not None
    print(
        f"validation: params={best_params} "
        f"f1={best_val_metrics['f1']:.4f} recall={best_val_metrics['recall']:.4f} "
        f"pr_auc={best_val_metrics['pr_auc']:.4f}"
    )

    run_dir = OUTPUT_ROOT / "experiments" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    test_probability = best_model.predict_proba(test_features)[:, 1]
    test_prediction = (test_probability >= 0.5).astype(np.int64)
    elapsed = time.perf_counter() - start

    overall = binary_metrics(test_y, test_prediction)
    overall.update(probability_metrics(test_y, test_probability))
    metadata = read_metadata(window_root / "test_windows.csv")
    if len(metadata) != len(window_ids) or any(
        row["window_id"] != str(window_id) for row, window_id in zip(metadata, window_ids)
    ):
        raise ValueError("Test metadata order does not match the tensor file")
    datasets = np.asarray([row["dataset"] for row in metadata])
    per_dataset: Dict[str, object] = {}
    for dataset in sorted(set(datasets.tolist())):
        mask = datasets == dataset
        metrics = binary_metrics(test_y[mask], test_prediction[mask])
        metrics.update(probability_metrics(test_y[mask], test_probability[mask]))
        per_dataset[dataset] = metrics

    with (run_dir / "test_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fields = [
            "window_id", "dataset", "sequence_id", "true_label",
            "predicted_label", "fall_probability",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writerow(dict(zip(fields, fields)))
        for row, true_label, predicted, probability in zip(
            metadata, test_y, test_prediction, test_probability
        ):
            writer.writerow(
                {
                    "window_id": row["window_id"],
                    "dataset": row["dataset"],
                    "sequence_id": row["sequence_id"],
                    "true_label": int(true_label),
                    "predicted_label": int(predicted),
                    "fall_probability": round(float(probability), 6),
                }
            )

    summary: Dict[str, object] = {
        "model_name": "random_forest",
        "parameter_count": int(sum(tree.tree_.node_count for tree in best_model.estimators_)),
        "seed": int(args.seed),
        "pool_statistics": list(POOL_STATISTICS),
        "pooled_feature_count": int(train_features.shape[1]),
        "best_params": best_params,
        "best_validation_f1": float(best_val_metrics["f1"]),
        "best_validation_recall": float(best_val_metrics["recall"]),
        "best_validation_pr_auc": float(best_val_metrics["pr_auc"]),
        "selection_metric": "f1",
        "test_set_used": False,
        "config": {
            "model_name": "random_forest",
            "random_seed": int(args.seed),
            "window_root": "temporal_windows",
            "feature_set": "full",
        },
    }
    save_json(run_dir / "training_summary.json", summary)

    # Feature importance of the selected forest, grouped per original feature
    # so the thesis can discuss which posture/geometry/motion cues matter.
    names_path = window_root / "feature_names.json"
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))
        raw_importance = np.zeros(len(names), dtype=np.float64)
        for index, name in enumerate(names):
            positions = [
                len(names) * statistic_index + index
                for statistic_index in range(len(POOL_STATISTICS))
            ]
            raw_importance[index] = float(
                np.mean(best_model.feature_importances_[positions])
            )
        groups: Dict[str, float] = {}
        for index, name in enumerate(names):
            if name == "pose_valid":
                group = "valid"
            elif name.startswith("pose_"):
                group = "pose"
            elif name.endswith(("_velocity_x", "_velocity_y", "_acceleration_x", "_acceleration_y")):
                group = "motion"
            else:
                group = "geometry"
            groups[group] = groups.get(group, 0.0) + float(raw_importance[index])
        save_json(
            run_dir / "feature_importance.json",
            {
                "by_group": {key: round(value, 6) for key, value in groups.items()},
                "top_features": [
                    {"feature": names[index], "importance": round(float(raw_importance[index]), 6)}
                    for index in np.argsort(raw_importance)[::-1][:15]
                ],
            },
        )

    report: Dict[str, object] = {
        "model_name": "random_forest",
        "test_samples": len(test_y),
        "inference_seconds": elapsed,
        "milliseconds_per_window": elapsed * 1000.0 / len(test_y),
        "overall": overall,
        "per_dataset": per_dataset,
    }
    save_json(run_dir / "test_metrics.json", report)
    print(
        f"test: accuracy={overall['accuracy']:.4f} precision={overall['precision']:.4f} "
        f"recall={overall['recall']:.4f} f1={overall['f1']:.4f} "
        f"pr_auc={overall['pr_auc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
