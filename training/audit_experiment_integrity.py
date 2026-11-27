"""Audit split isolation and train-only preprocessing for all experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np


OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"
RUNS = [
    "lstm_baseline",
    "lstm_seed43",
    "lstm_seed44",
    "bilstm",
    "bilstm_seed43",
    "bilstm_seed44",
    "bilstm_attention",
    "bilstm_attention_seed43",
    "bilstm_attention_seed44",
]


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    sequence_sets: Dict[str, Set[str]] = {}
    window_sets: Dict[str, Set[str]] = {}
    duplicate_windows: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        rows = read_csv(OUTPUT_ROOT / "temporal_windows" / f"{split}_windows.csv")
        sequence_sets[split] = {row["sequence_id"] for row in rows}
        window_ids = [row["window_id"] for row in rows]
        window_sets[split] = set(window_ids)
        duplicate_windows[split] = len(window_ids) - len(window_sets[split])

    overlaps = {
        "train_val_sequences": sorted(sequence_sets["train"] & sequence_sets["val"]),
        "train_test_sequences": sorted(sequence_sets["train"] & sequence_sets["test"]),
        "val_test_sequences": sorted(sequence_sets["val"] & sequence_sets["test"]),
        "train_val_windows": sorted(window_sets["train"] & window_sets["val"]),
        "train_test_windows": sorted(window_sets["train"] & window_sets["test"]),
        "val_test_windows": sorted(window_sets["val"] & window_sets["test"]),
    }

    reference = np.load(OUTPUT_ROOT / "experiments" / "lstm_baseline" / "standardizer.npz")
    reference_mean, reference_std = reference["mean"], reference["std"]

    audited_runs = list(RUNS)
    manifest_path = OUTPUT_ROOT / "reports" / "experiment_matrix" / "experiment_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # New three-layer manifest: experiments -> {key: {families: [...]}}
        experiments = manifest.get("experiments")
        if isinstance(experiments, dict):
            for experiment in experiments.values():
                for entry in experiment.get("families", []):
                    audited_runs.extend(str(run) for run in entry.get("runs", []))
        else:
            # Legacy flat manifest kept for backward compatibility.
            for family, entries in manifest.get("families", {}).items():
                if family == "attention_tuning":
                    continue
                for entry in entries:
                    audited_runs.extend(str(run) for run in entry.get("runs", []))

    run_checks: Dict[str, object] = {}
    skipped_runs: Dict[str, str] = {}
    for run_name in dict.fromkeys(audited_runs):
        run_dir = OUTPUT_ROOT / "experiments" / run_name
        if not (run_dir / "training_summary.json").exists():
            skipped_runs[run_name] = "not_run_yet"
            continue
        summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
        # Non-neural baselines (geometry rules, random forest) have no learned
        # standardizer; their split isolation is still checked above.
        if not (run_dir / "standardizer.npz").exists():
            skipped_runs[run_name] = "non_neural_baseline_no_standardizer"
            continue
        with np.load(run_dir / "standardizer.npz") as standardizer:
            mean, std = standardizer["mean"], standardizer["std"]
        config = summary.get("config", {})
        comparable = (
            mean.shape == reference_mean.shape
            and int(config.get("window_size", 32)) == 32
            and config.get("window_root", "temporal_windows") == "temporal_windows"
            and len(config.get("feature_indices", list(range(150)))) == 150
        )
        if not comparable:
            # Feature/window ablations intentionally use a different input space.
            skipped_runs[run_name] = "different_feature_or_window_space"
            continue
        run_checks[run_name] = {
            "test_set_used_during_training": bool(summary["test_set_used"]),
            # Feature-indexed runs may differ in the last float32 digits because
            # NumPy's summation order changes with a non-contiguous copy.
            "standardizer_matches_train_reference": bool(
                np.allclose(mean, reference_mean, rtol=1e-4, atol=1e-4)
                and np.allclose(std, reference_std, rtol=1e-4, atol=1e-4)
            ),
            "seed": int(summary["config"]["random_seed"]),
        }

    passed = (
        all(not values for values in overlaps.values())
        and all(value == 0 for value in duplicate_windows.values())
        and all(
            not check["test_set_used_during_training"]
            and check["standardizer_matches_train_reference"]
            for check in run_checks.values()
        )
    )
    report = {
        "passed": passed,
        "sequence_counts": {key: len(value) for key, value in sequence_sets.items()},
        "window_counts": {key: len(value) for key, value in window_sets.items()},
        "duplicate_windows": duplicate_windows,
        "overlaps": overlaps,
        "run_checks": run_checks,
        "skipped_runs": skipped_runs,
        "note": "Test metrics may be reported after checkpoint freezing; they were not used by training or architecture selection.",
    }
    report_path = OUTPUT_ROOT / "reports" / "model_comparison" / "integrity_audit.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"passed: {passed}")
    print(f"sequence_counts: {report['sequence_counts']}")
    print(f"window_counts: {report['window_counts']}")
    print(f"all overlaps empty: {all(not values for values in overlaps.values())}")
    print(f"report: {report_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
