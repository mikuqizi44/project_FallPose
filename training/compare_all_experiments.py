"""Aggregate the three experiment layers into validation-first thesis reports.

One report per research question:
    experiment1_algorithm.*  - which method is best overall
    experiment2_structure.*  - do bidirectionality / attention help
    experiment3_feature.*    - do geometry / motion features contribute

Selection uses validation metrics only.  Test metrics are reported for
description after the model is frozen; they never decide deployment.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"
REPORT_DIR = OUTPUT_ROOT / "reports" / "experiment_matrix"
MANIFEST_PATH = REPORT_DIR / "experiment_manifest.json"

EXPERIMENT_FILES = {
    "algorithm": "experiment1_algorithm",
    "structure": "experiment2_structure",
    "feature": "experiment3_feature",
}
EXPERIMENT_TITLES = {
    "algorithm": "Experiment 1 - Algorithm comparison",
    "structure": "Experiment 2 - Network structure comparison",
    "feature": "Experiment 3 - Input feature ablation",
}
METRIC_FIELDS = (
    "val_f1", "val_recall", "val_pr_auc",
    "test_accuracy", "test_precision", "test_recall", "test_f1",
    "test_pr_auc", "test_roc_auc",
)


def read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def mean_std(values: List[float]) -> Dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return {"mean": float(array.mean()), "std": std}


def run_metrics(run_name: str) -> Dict[str, float]:
    run_dir = OUTPUT_ROOT / "experiments" / run_name
    test = read_json(run_dir / "test_metrics.json")
    overall = test["overall"]
    metrics: Dict[str, float] = {
        "test_accuracy": float(overall["accuracy"]),
        "test_precision": float(overall["precision"]),
        "test_recall": float(overall["recall"]),
        "test_f1": float(overall["f1"]),
        "test_pr_auc": float(overall.get("pr_auc", 0.0)),
        "test_roc_auc": float(overall.get("roc_auc", 0.0)),
        "milliseconds_per_window": float(test["milliseconds_per_window"]),
    }
    for dataset, values in test.get("per_dataset", {}).items():
        key = "ur_fall" if dataset == "UR-Fall" else "gmdcsa24"
        metrics[f"{key}_recall"] = float(values["recall"])
        metrics[f"{key}_f1"] = float(values["f1"])
        metrics[f"{key}_pr_auc"] = float(values.get("pr_auc", 0.0))
    summary_path = run_dir / "training_summary.json"
    if summary_path.exists():
        summary = read_json(summary_path)
        metrics["val_f1"] = float(summary.get("best_validation_f1", 0.0))
        metrics["val_recall"] = float(summary.get("best_validation_recall", 0.0))
        metrics["val_pr_auc"] = float(summary.get("best_validation_pr_auc", 0.0))
    else:
        # The geometry-rule baseline stores validation metrics inside its
        # test report instead of a separate training summary.
        validation = test.get("validation_metrics", {})
        metrics["val_f1"] = float(validation.get("f1", 0.0))
        metrics["val_recall"] = float(validation.get("recall", 0.0))
        metrics["val_pr_auc"] = 0.0
    return metrics


def family_rows(families: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for entry in families:
        runs = [str(name) for name in entry["runs"]]
        individual = [run_metrics(run_name) for run_name in runs]
        row: Dict[str, object] = {
            "variant": entry["label"],
            "runs": "|".join(runs),
            "seeds": "|".join(str(seed) for seed in entry.get("seeds", [])),
            "note": entry.get("note", ""),
        }
        for metric in METRIC_FIELDS:
            aggregate = mean_std([float(item[metric]) for item in individual])
            row[f"{metric}_mean"] = round(aggregate["mean"], 6)
            row[f"{metric}_std"] = round(aggregate["std"], 6)
        for key in ("ur_fall_recall", "gmdcsa24_recall", "ur_fall_f1", "gmdcsa24_f1",
                    "milliseconds_per_window"):
            row[key] = round(float(individual[0].get(key, 0.0)), 6)
        rows.append(row)
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_experiment(path: Path, rows: List[Dict[str, object]], title: str, key: str) -> None:
    if key == "feature":
        widths = [133, 142, 150]
        figure, axis = plt.subplots(figsize=(7.5, 5))
        axis.plot(widths, [float(row["val_f1_mean"]) for row in rows], "o-", label="Validation F1")
        axis.plot(widths, [float(row["test_f1_mean"]) for row in rows], "s-", label="Test F1")
        axis.plot(widths, [float(row["test_recall_mean"]) for row in rows], "^-", label="Test Recall")
        axis.set_xticks(widths)
        axis.set_xlabel("Input feature dimension")
        axis.set_ylim(0.0, 1.05)
        axis.set_title(title)
        axis.legend()
        axis.grid(alpha=0.25)
        figure.tight_layout()
        figure.savefig(path, dpi=180)
        plt.close(figure)
        return

    labels = [f"V{i}" for i in range(len(rows))]
    x = np.arange(len(labels))
    width = 0.26
    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].bar(x - width, [float(row["val_f1_mean"]) for row in rows], width,
                yerr=[float(row["val_f1_std"]) for row in rows], capsize=4, label="Validation F1")
    axes[0].bar(x, [float(row["val_recall_mean"]) for row in rows], width,
                yerr=[float(row["val_recall_std"]) for row in rows], capsize=4, label="Validation Recall")
    axes[0].bar(x + width, [float(row["val_pr_auc_mean"]) for row in rows], width,
                label="Validation PR-AUC")
    axes[0].set_xticks(x, labels)
    axes[0].set_xlabel("V0=first variant, V1=second, ... (see CSV 'variant' column)")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Validation-only selection")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x - width / 2, [float(row["test_recall_mean"]) for row in rows], width,
                yerr=[float(row["test_recall_std"]) for row in rows], capsize=4, label="Test Recall")
    axes[1].bar(x + width / 2, [float(row["test_f1_mean"]) for row in rows], width,
                yerr=[float(row["test_f1_std"]) for row in rows], capsize=4, label="Test F1")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("V0=first variant, V1=second, ... (see CSV 'variant' column)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Held-out test report (not used for selection)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Run run_experiment_matrix.py first (missing {MANIFEST_PATH})")
    manifest = read_json(MANIFEST_PATH)
    experiments = manifest.get("experiments", {})
    if not isinstance(experiments, dict) or not experiments:
        raise ValueError("Manifest has no experiment layers; rerun run_experiment_matrix.py")

    overall_summary: Dict[str, object] = {
        "selection_rule": (
            "Validation F1 (then validation recall, validation PR-AUC) decides the "
            "deployed model. Test metrics are descriptive only."
        ),
        "test_set_used_for_selection": False,
        "experiments": {},
    }

    for key, stem in EXPERIMENT_FILES.items():
        spec = experiments.get(key)
        if not spec:
            continue
        rows = family_rows(list(spec["families"]))
        if not rows:
            continue
        best = max(rows, key=lambda row: float(row["val_f1_mean"]))
        write_csv(REPORT_DIR / f"{stem}.csv", rows)
        plot_experiment(REPORT_DIR / f"{stem}.png", rows, EXPERIMENT_TITLES[key], key)
        details = {
            "title": spec.get("title"),
            "question": spec.get("question"),
            "control": spec.get("control", ""),
            "selected_variant_by_validation": best["variant"],
            "selected_validation_f1_mean": best["val_f1_mean"],
            "rows": rows,
        }
        with (REPORT_DIR / f"{stem}.json").open("w", encoding="utf-8") as handle:
            json.dump(details, handle, ensure_ascii=False, indent=2)
        overall_summary["experiments"][key] = {
            "selected_variant_by_validation": best["variant"],
            "selected_validation_f1_mean": best["val_f1_mean"],
        }
        print(f"[{key}] winner by validation: {best['variant']} (val_f1={best['val_f1_mean']:.4f})")
        for row in rows:
            print(
                f"  {row['variant']}: val_f1={row['val_f1_mean']:.4f} "
                f"test_recall={row['test_recall_mean']:.4f} test_f1={row['test_f1_mean']:.4f} "
                f"test_pr_auc={row['test_pr_auc_mean']:.4f}"
            )

    with (REPORT_DIR / "all_experiments.json").open("w", encoding="utf-8") as handle:
        json.dump(overall_summary, handle, ensure_ascii=False, indent=2)
    print(f"reports: {REPORT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
