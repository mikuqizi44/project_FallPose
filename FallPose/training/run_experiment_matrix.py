"""One-command runner for the thesis's three-layer experiment matrix.

The experiments are deliberately organised into three independent layers,
because they answer three different research questions and must not be lumped
together under a single label "ablation":

    Experiment 1 - Algorithm comparison
        Which method is best overall?
        geometry rules / random forest / LSTM / BiLSTM / BiLSTM-Attention

    Experiment 2 - Network-structure comparison
        Do the bidirectional structure and the attention mechanism help?
        LSTM -> BiLSTM -> BiLSTM-Attention (controlled: only the structure
        changes, loss / features / window / seeds are identical)

    Experiment 3 - Input-feature ablation
        Do geometry and motion features contribute?
        133-d pose -> 142-d pose+geometry -> 150-d full (controlled: the
        BiLSTM-Attention algorithm is fixed, only the input width changes)

Selection discipline: every deep model trains on train, is selected on
validation, and is evaluated once on the frozen held-out test split.  Test
metrics never influence model selection.

Examples
--------
    python output/training/run_experiment_matrix.py --experiment all
    python output/training/run_experiment_matrix.py --experiment structure
    python output/training/run_experiment_matrix.py --experiment feature --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "output"
REPORT_DIR = OUTPUT_ROOT / "reports" / "experiment_matrix"
MANIFEST_PATH = REPORT_DIR / "experiment_manifest.json"
DEFAULT_SEEDS = [42, 43, 44]
V2_CONFIG = "configs/bilstm_attention_v2.json"

# Focal loss was chosen by the validation-only tuning phase; it is applied
# uniformly inside Experiments 2 and 3 so those comparisons stay controlled.
FOCAL = ["--loss", "focal", "--focal-alpha", "0.25,0.75", "--focal-gamma", "2"]

STRUCT_LSTM = [
    "--bidirectional", "false", "--use-attention", "false",
    "--use-final-state", "false", "--use-layer-norm", "false",
] + FOCAL

STRUCT_BILSTM = [
    "--bidirectional", "true", "--use-attention", "false",
    "--use-final-state", "true", "--use-layer-norm", "false",
] + FOCAL

STRUCT_ATTENTION = [
    "--bidirectional", "true", "--use-attention", "true",
    "--attention-type", "multihead", "--attention-heads", "4",
    "--use-final-state", "true", "--use-layer-norm", "true",
] + FOCAL

# Attention configuration search (validation only).  Kept as documentation of
# how the focal-loss / multi-head recipe was selected.
TUNING_EXPERIMENTS: List[Dict[str, object]] = [
    {"label": "Attention基线(多头+混合池化)", "run": "tune_attention_mha_hybrid", "config": V2_CONFIG, "overrides": []},
    {"label": "Attention加性+混合池化", "run": "tune_attention_additive_hybrid", "config": V2_CONFIG, "overrides": ["--attention-type", "additive"]},
    {"label": "Attention多头+纯注意力池化", "run": "tune_attention_mha_pure", "config": V2_CONFIG, "overrides": ["--use-final-state", "false", "--use-layer-norm", "false"]},
    {"label": "Attention加性+纯注意力池化", "run": "tune_attention_additive_pure", "config": V2_CONFIG, "overrides": ["--attention-type", "additive", "--use-final-state", "false", "--use-layer-norm", "false"]},
    {"label": "Attention 128维注意力", "run": "tune_attention_size128", "config": V2_CONFIG, "overrides": ["--attention-size", "128", "--attention-heads", "8"]},
    {"label": "Attention Focal Loss", "run": "tune_attention_focal", "config": V2_CONFIG, "overrides": FOCAL},
    {"label": "Attention PR-AUC选模", "run": "tune_attention_prauc", "config": V2_CONFIG, "overrides": ["--selection-metric", "pr_auc"]},
]

# ---------------------------------------------------------------------------
# Three experiment layers.  Each family lists the runs that produce one row in
# that experiment's report.  Reused runs (rule / main_*) were trained earlier
# with their representative configurations; new runs (rf / struct_* / feat_*)
# are controlled comparisons executed by this script.
# ---------------------------------------------------------------------------
EXPERIMENTS: Dict[str, Dict[str, object]] = {
    "algorithm": {
        "title": "实验一 算法对比",
        "question": "哪种方法整体效果最好？",
        "families": [
            {
                "label": "几何规则", "run": "rule_baseline", "kind": "rule", "seeds": [42],
                "note": "验证集搜索阈值的可解释规则基线",
            },
            {
                "label": "随机森林", "run": "algorithm_rf", "kind": "rf", "seeds": DEFAULT_SEEDS,
                "note": "时序统计汇聚 + 随机森林，验证集网格搜索超参",
            },
            {
                "label": "LSTM", "run": "main_lstm", "config": "configs/lstm_baseline.json",
                "seeds": DEFAULT_SEEDS, "note": "单向 LSTM 基线",
            },
            {
                "label": "BiLSTM", "run": "main_bilstm", "config": "configs/bilstm.json",
                "seeds": DEFAULT_SEEDS, "note": "双向 LSTM",
            },
            {
                "label": "BiLSTM-Attention", "run": "main_attention", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": FOCAL, "note": "双向 LSTM + 时间注意力",
            },
        ],
    },
    "structure": {
        "title": "实验二 网络结构比较",
        "question": "双向结构和注意力机制是否带来性能提升？",
        "control": "同一配置、同一 150 维输入、同一 Focal Loss、同一种子；仅改变网络结构开关",
        "families": [
            {
                "label": "LSTM(单向)", "run": "struct_lstm", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": STRUCT_LSTM,
                "note": "单向前向 LSTM，末端时刻输出",
            },
            {
                "label": "BiLSTM(双向)", "run": "struct_bilstm", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": STRUCT_BILSTM,
                "note": "在 LSTM 基础上仅增加双向结构",
            },
            {
                "label": "BiLSTM-Attention", "run": "struct_attention", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": STRUCT_ATTENTION,
                "note": "在 BiLSTM 基础上仅增加时间注意力",
            },
        ],
    },
    "feature": {
        "title": "实验三 输入特征消融",
        "question": "不同特征组合是否有贡献？",
        "control": "固定 BiLSTM-Attention 算法、同一配置/损失/种子；仅改变输入特征维度",
        "families": [
            {
                "label": "133维 姿态特征", "run": "feat_133", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": STRUCT_ATTENTION + ["--feature-set", "pose"],
                "note": "33关键点×4 + 有效掩码；不含几何与运动特征",
            },
            {
                "label": "142维 姿态+几何", "run": "feat_142", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": STRUCT_ATTENTION + ["--feature-set", "pose_geometry"],
                "note": "在 133 维基础上增加 9 维几何特征",
            },
            {
                "label": "150维 完整时空特征", "run": "feat_150", "config": V2_CONFIG,
                "seeds": DEFAULT_SEEDS, "overrides": STRUCT_ATTENTION + ["--feature-set", "full"],
                "note": "在 142 维基础上增加 8 维速度/加速度运动特征",
            },
        ],
    },
}


def read_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_name_for(base: str, seed: int) -> str:
    return base if seed == 42 else f"{base}_seed{seed}"


def run_command(command: List[str], log_path: Path, dry_run: bool) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"$ {printable}")
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            [str(part) for part in command],
            cwd=OUTPUT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        log.write(process.stdout or "")
    if process.returncode != 0:
        raise RuntimeError(f"Command failed (see {log_path}): {printable}")


def is_complete(run_name: str) -> bool:
    run_dir = OUTPUT_ROOT / "experiments" / run_name
    return (run_dir / "training_summary.json").exists() and (
        run_dir / "test_metrics.json"
    ).exists()


def train_and_evaluate(
    spec: Dict[str, object],
    seed: int,
    max_epochs: int | None,
    force: bool,
    dry_run: bool,
) -> str:
    base_run = str(spec["run"])
    run_name = run_name_for(base_run, seed)
    kind = str(spec.get("kind", "deep"))

    if kind in ("rule", "rf"):
        if is_complete(run_name) and not force and not dry_run:
            print(f"[skip] {run_name}")
            return run_name
        if kind == "rule":
            command = [sys.executable, OUTPUT_ROOT / "training" / "evaluate_rule_baseline.py"]
        else:
            command = [
                sys.executable, OUTPUT_ROOT / "training" / "train_random_forest.py",
                "--run-name", run_name, "--seed", str(seed), "--grid",
            ]
        run_command(command, REPORT_DIR / "logs" / f"{run_name}_train.log", dry_run)
        return run_name

    overrides = [str(item) for item in spec.get("overrides", [])]
    command: List[str] = [
        sys.executable,
        OUTPUT_ROOT / "training" / "train_lstm.py",
        "--config", OUTPUT_ROOT / str(spec["config"]),
        "--run-name", run_name,
        "--seed", str(seed),
    ]
    if max_epochs is not None:
        command.extend(["--max-epochs", str(max_epochs)])
    command.extend(overrides)
    if not (is_complete(run_name) and not force and not dry_run):
        run_command(command, REPORT_DIR / "logs" / f"{run_name}_train.log", dry_run)

    eval_command = [
        sys.executable,
        OUTPUT_ROOT / "training" / "evaluate_sequence_model.py",
        "--run-name", run_name,
    ]
    run_command(eval_command, REPORT_DIR / "logs" / f"{run_name}_eval.log", dry_run)
    return run_name


def best_attention_from_tuning(max_epochs: int | None, force: bool, dry_run: bool) -> Dict[str, object]:
    candidates: List[Dict[str, object]] = []
    for spec in TUNING_EXPERIMENTS:
        run_name = str(spec["run"])
        command: List[str] = [
            sys.executable, OUTPUT_ROOT / "training" / "train_lstm.py",
            "--config", OUTPUT_ROOT / str(spec["config"]), "--run-name", run_name,
        ]
        if max_epochs is not None:
            command.extend(["--max-epochs", str(max_epochs)])
        command.extend(str(item) for item in spec.get("overrides", []))
        summary_path = OUTPUT_ROOT / "experiments" / run_name / "training_summary.json"
        if not (summary_path.exists() and not force and not dry_run):
            run_command(command, REPORT_DIR / "logs" / f"{run_name}_train.log", dry_run)
        if dry_run or not summary_path.exists():
            continue
        summary = read_json(summary_path)
        candidates.append(
            {
                "label": spec["label"], "run": run_name,
                "overrides": list(spec.get("overrides", [])),
                "best_validation_f1": float(summary["best_validation_f1"]),
                "best_validation_recall": float(summary["best_validation_recall"]),
                "best_validation_pr_auc": float(summary.get("best_validation_pr_auc", 0.0)),
            }
        )
    if not candidates:
        return {"overrides": [], "selected": None, "candidates": []}
    best = max(
        candidates,
        key=lambda item: (item["best_validation_f1"], item["best_validation_recall"], item["best_validation_pr_auc"]),
    )
    print(f"[attention tuning] selected {best['run']} val_f1={best['best_validation_f1']:.4f}")
    return {"overrides": list(best["overrides"]), "selected": best, "candidates": candidates}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment", choices=("algorithm", "structure", "feature", "tune", "all"), default="all",
        help="Which experiment layer to run; 'all' runs the tune phase then all three.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Rerun completed experiments.")
    parser.add_argument(
        "--only-runs", nargs="*", default=None,
        help="Restrict to these run prefixes (without seed suffix).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seeds": args.seeds,
        "max_epochs": args.max_epochs,
        "best_attention": {"overrides": [], "selected": None},
        "experiments": {},
    }
    if MANIFEST_PATH.exists() and not args.dry_run:
        old = read_json(MANIFEST_PATH)
        if isinstance(old.get("experiments"), dict):
            manifest["experiments"] = old["experiments"]
        manifest["best_attention"] = old.get("best_attention", manifest["best_attention"])

    if args.experiment in ("tune", "all"):
        manifest["best_attention"] = best_attention_from_tuning(
            args.max_epochs, args.force, args.dry_run
        )

    if args.experiment in ("algorithm", "structure", "feature", "all"):
        experiment_keys = (
            ["algorithm", "structure", "feature"] if args.experiment == "all" else [args.experiment]
        )
        for key in experiment_keys:
            spec = EXPERIMENTS[key]
            families: List[Dict[str, object]] = []
            for family in spec["families"]:  # type: ignore[union-attr]
                if args.only_runs and str(family["run"]) not in args.only_runs:
                    continue
                seeds = [int(seed) for seed in family.get("seeds", args.seeds)]
                runs: List[str] = []
                for seed in seeds:
                    runs.append(
                        train_and_evaluate(family, seed, args.max_epochs, args.force, args.dry_run)
                    )
                families.append(
                    {
                        "label": family["label"],
                        "runs": runs,
                        "seeds": seeds,
                        "note": family.get("note", ""),
                        "config": family.get("config"),
                        "overrides": family.get("overrides", []),
                    }
                )
            manifest["experiments"][key] = {
                "title": spec["title"],
                "question": spec["question"],
                "control": spec.get("control", ""),
                "families": families,
            }

    if not args.dry_run:
        with MANIFEST_PATH.open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
        print(f"manifest: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
