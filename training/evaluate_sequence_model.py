"""Evaluate one frozen sequence model on the held-out test split."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
if str(OUTPUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUTPUT_ROOT))

from models import create_sequence_model
from training.training_utils import (
    binary_metrics,
    load_window_file,
    probability_metrics,
    save_json,
    standardize,
)


def read_metadata(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--window-root",
        type=Path,
        default=None,
        help="Override the window directory recorded in the checkpoint.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = OUTPUT_ROOT / "experiments" / args.run_name
    checkpoint_files = list(run_dir.glob("best_*.pt"))
    if len(checkpoint_files) != 1:
        raise ValueError(f"Expected one best_*.pt in {run_dir}, found {len(checkpoint_files)}")
    checkpoint_path = checkpoint_files[0]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = create_sequence_model(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    recorded_root = config.get("window_root", "temporal_windows")
    recorded_path = Path(recorded_root)
    window_root = (
        recorded_path if recorded_path.is_absolute() else OUTPUT_ROOT / recorded_path
    )
    if args.window_root is not None:
        window_root = args.window_root
    test_x, test_y, window_ids = load_window_file(window_root / "test_windows.npz")
    if "feature_indices" in config:
        indices = [int(index) for index in config["feature_indices"]]
        if indices != list(range(test_x.shape[2])):
            test_x = test_x[:, :, indices]
    elif "feature_end" in config:
        test_x = test_x[:, :, : int(config["feature_end"])]
    test_x = standardize(test_x, checkpoint["mean"], checkpoint["std"])
    tensor = torch.from_numpy(test_x).to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        predictions = logits.argmax(dim=1).cpu().numpy()
    elapsed = time.perf_counter() - start

    metadata = read_metadata(window_root / "test_windows.csv")
    if len(metadata) != len(window_ids) or any(
        row["window_id"] != str(window_id) for row, window_id in zip(metadata, window_ids)
    ):
        raise ValueError("Test metadata order does not match the tensor file")
    overall = binary_metrics(test_y, predictions)
    overall.update(probability_metrics(test_y, probabilities))
    datasets = np.asarray([row["dataset"] for row in metadata])
    per_dataset: Dict[str, object] = {}
    for dataset in sorted(set(datasets.tolist())):
        mask = datasets == dataset
        metrics = binary_metrics(test_y[mask], predictions[mask])
        metrics.update(probability_metrics(test_y[mask], probabilities[mask]))
        per_dataset[dataset] = metrics

    with (run_dir / "test_predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fields = [
            "window_id",
            "dataset",
            "sequence_id",
            "true_label",
            "predicted_label",
            "fall_probability",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, true_label, predicted, probability in zip(
            metadata, test_y, predictions, probabilities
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

    report: Dict[str, object] = {
        "model_name": config["model_name"],
        "checkpoint": str(checkpoint_path),
        "best_epoch": int(checkpoint["best_epoch"]),
        "test_samples": len(test_y),
        "inference_seconds": elapsed,
        "milliseconds_per_window": elapsed * 1000.0 / len(test_y),
        "overall": overall,
        "per_dataset": per_dataset,
    }
    save_json(run_dir / "test_metrics.json", report)
    print(
        f"{config['model_name']}: accuracy={overall['accuracy']:.4f} "
        f"precision={overall['precision']:.4f} recall={overall['recall']:.4f} "
        f"f1={overall['f1']:.4f} pr_auc={overall['pr_auc']:.4f}"
    )
    print(f"confusion_matrix: {overall['confusion_matrix']}")
    for dataset, metrics in per_dataset.items():
        print(f"{dataset}: recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
