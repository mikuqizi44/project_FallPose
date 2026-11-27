"""Summarise false alarms and missed falls from a frozen model's predictions.

The script consumes ``test_predictions.csv`` produced by the evaluation step.
It never changes a model or a threshold; it only describes failure cases so the
thesis can discuss light, occlusion, view angle and fall-like actions with
concrete evidence.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--high-confidence", type=float, default=0.8,
        help="Probability threshold used only to describe confident false alarms.",
    )
    parser.add_argument(
        "--low-confidence", type=float, default=0.2,
        help="Probability threshold used only to describe confident missed falls.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = OUTPUT_ROOT / "experiments" / args.run_name
    predictions = read_csv(run_dir / "test_predictions.csv")
    if not predictions:
        raise ValueError(f"No predictions found in {run_dir}")

    by_dataset: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {"normal": 0, "fall": 0, "fp": 0, "fn": 0, "tp": 0, "tn": 0}
    )
    by_sequence: Dict[str, Dict[str, object]] = defaultdict(
        lambda: {
            "dataset": "", "fp": 0, "fn": 0, "tp": 0, "tn": 0,
            "fp_probability_sum": 0.0, "fn_probability_sum": 0.0,
        }
    )
    probabilities = {"fp": [], "fn": [], "tp": [], "tn": []}
    for row in predictions:
        dataset = row["dataset"]
        sequence = row["sequence_id"]
        truth = int(row["true_label"])
        predicted = int(row["predicted_label"])
        probability = float(row["fall_probability"])
        outcome = "tp" if truth and predicted else "tn" if not truth and not predicted else "fn" if truth else "fp"
        by_dataset[dataset][outcome] += 1
        by_dataset[dataset]["fall" if truth else "normal"] += 1
        record = by_sequence[sequence]
        record["dataset"] = dataset
        record[outcome] += 1
        if outcome == "fp":
            record["fp_probability_sum"] += probability
        if outcome == "fn":
            record["fn_probability_sum"] += probability
        probabilities[outcome].append(probability)

    summaries: List[Dict[str, object]] = []
    for sequence, record in by_sequence.items():
        fp = int(record["fp"])
        fn = int(record["fn"])
        if not fp and not fn:
            continue
        summaries.append(
            {
                "sequence_id": sequence,
                "dataset": record["dataset"],
                "false_alarms": fp,
                "missed_falls": fn,
                "mean_false_alarm_probability": round(
                    float(record["fp_probability_sum"]) / fp, 4
                ) if fp else 0.0,
                "mean_missed_fall_probability": round(
                    float(record["fn_probability_sum"]) / fn, 4
                ) if fn else 0.0,
            }
        )
    summaries.sort(key=lambda item: (item["false_alarms"] + item["missed_falls"]), reverse=True)

    cache_rows = {
        row["sequence_id"]: row
        for row in read_csv(OUTPUT_ROOT / "pose_cache" / "pose_cache_index.csv")
    }
    test_sequences = {row["sequence_id"] for row in predictions}
    total_seconds = 0.0
    for sequence in test_sequences:
        cache = cache_rows.get(sequence)
        if cache:
            total_seconds += float(cache["source_frames"]) / max(float(cache["source_fps"]), 1e-6)
    config = json.loads(
        (OUTPUT_ROOT / "configs" / "temporal_features.json").read_text(encoding="utf-8")
    )
    seconds_per_window = float(config["window_stride"]) / float(config["target_fps"])
    total_fp = sum(item["fp"] for item in by_dataset.values())
    total_fn = sum(item["fn"] for item in by_dataset.values())
    hours = total_seconds / 3600.0

    report: Dict[str, object] = {
        "run_name": args.run_name,
        "test_windows": len(predictions),
        "test_sequences": len(test_sequences),
        "test_video_hours": round(hours, 4),
        "false_alarm_windows": total_fp,
        "missed_fall_windows": total_fn,
        "false_alarm_windows_per_hour": round(total_fp / hours, 2) if hours else 0.0,
        "missed_fall_windows_per_hour": round(total_fn / hours, 2) if hours else 0.0,
        "high_confidence_false_alarms": sum(
            1 for value in probabilities["fp"] if value >= args.high_confidence
        ),
        "low_confidence_missed_falls": sum(
            1 for value in probabilities["fn"] if value <= args.low_confidence
        ),
        "by_dataset": {key: dict(value) for key, value in by_dataset.items()},
        "note": (
            "Rates are window-level: overlapping 32-frame windows are counted independently. "
            "They are not event-level false alarms per hour."
        ),
    }
    report_dir = OUTPUT_ROOT / "reports" / "error_analysis"
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / f"{args.run_name}_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    with (report_dir / f"{args.run_name}_failure_cases.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        fields = [
            "sequence_id", "dataset", "false_alarms", "missed_falls",
            "mean_false_alarm_probability", "mean_missed_fall_probability",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    print(f"false_alarms={total_fp} missed_falls={total_fn} video_hours={hours:.2f}")
    print(f"high_confidence_false_alarms={report['high_confidence_false_alarms']}")
    print(f"failure_cases: {report_dir / (args.run_name + '_failure_cases.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
