"""Export a clean, privacy-safe source tree for publishing to GitHub.

The working repository tracks 50k+ files including a full .venv, thesis
docx/pptx files with personal identity,答辩材料, raw datasets and every
historical checkpoint.  None of that belongs in a public repo.  This script
writes a whitelist-only mirror to ``github_export/`` that contains exactly
what an open-source release should: runtime + training code, configs, the
selected model, technical docs, and packaging tooling.

Usage:
    .venv\\Scripts\\python.exe release_kit\\export_github.py
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

KIT = Path(__file__).resolve().parent
ROOT = KIT.parent
EXPORT = ROOT / "github_export" / "FallPose"

# Code + configs that define the system and are safe to share.
CODE_FILES = (
    "runtime_paths.py", "requirements.txt", "requirements-py38.txt", "environment.yml",
    "app/__init__.py", "app/realtime_app.py",
    "inference/__init__.py", "inference/alarm_state_machine.py",
    "inference/model_runtime.py", "inference/posture.py",
    "models/__init__.py", "models/sequence_models.py",
    "data_pipeline/__init__.py", "data_pipeline/build_temporal_windows.py",
    "data_pipeline/mediapipe_runtime.py",     "data_pipeline/extract_pose_batch.py",
    "data_pipeline/visualize_pose.py",
    "data_pipeline/build_manifests.py",
    "training/__init__.py", "training/training_utils.py",
    "training/train_lstm.py", "training/evaluate_sequence_model.py",
    "training/train_random_forest.py", "training/run_experiment_matrix.py",
    "training/compare_all_experiments.py", "training/analyze_failures.py",
    "training/audit_experiment_integrity.py",
    "configs/pose_extraction.json", "configs/temporal_features.json",
    "configs/lstm_baseline.json", "configs/bilstm.json",
    "configs/bilstm_attention.json", "configs/bilstm_attention_v2.json",
    "deployment/selected_model.json", "deployment/alarm_thresholds.json",
    "temporal_windows/feature_names.json",
    # Selected model only; historical checkpoints stay out of the repo.
    "experiments/main_attention/best_attention_v2.pt",
)

# Technical documentation only. Thesis drafts,开题报告,答辩PPT are excluded.
DOC_FILES = (
    "docs/项目技术说明与使用手册.md",
    "docs/第1步-数据审计与划分.md",
    "docs/第2步-MediaPipe单视频姿态可视化.md",
    "docs/第3步-批量姿态缓存.md",
    "docs/第4步-时序特征与窗口.md",
    "docs/第5步-LSTM基线训练.md",
    "docs/第6步-三层实验设计与模型对比.md",
    "docs/第7步-端到端推理与报警.md",
    "docs/第8步-PyQt实时系统.md",
    "docs/便携版使用与构建.md",
)

RELEASE_KIT_FILES = (
    "release_kit/README.md",
    "release_kit/FallPose.spec",
    "release_kit/entry.py",
    "release_kit/build_release.py",
    "release_kit/export_github.py",
    "release_kit/verify_frozen.py",
)

# Experiment report tables/figures that support the paper's conclusions.
REPORT_GLOBS = (
    "reports/experiment_matrix/experiment1_algorithm.*",
    "reports/experiment_matrix/experiment2_structure.*",
    "reports/experiment_matrix/experiment3_feature.*",
    "reports/model_comparison/模型对比结论.md",
)

GITIGNORE = """# Python
__pycache__/
*.py[cod]
.venv/
venv/
env/
build/
dist/

# Local data & caches (never commit datasets or derived caches)
data/
pose_cache/
temporal_windows/*.npz
temporal_windows_w24/
temporal_windows_w40/
events/
*.log

# Experiment / training artifacts (keep only the deployed model in repo)
experiments/*/
!experiments/main_attention/
!experiments/main_attention/best_attention_v2.pt

# Personal / thesis / office files
docs/*.docx
docs/*.pptx
docs/*.png
docs/~$*
**/*论文*
**/*开题*
**/*答辩*
thesis_work/
presentation_work/
presentations/
presentations_*/
code/
diagrams/

# Packaging outputs (distributed via Releases, not source control)
releases/
github_export/
.workbuddy/
.pytest_cache/
"""

LICENSE = """MIT License

Copyright (c) 2026 FallPose contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Note: third-party runtime dependencies (PyQt5, MediaPipe, PyTorch, OpenCV,
NumPy, etc.) keep their own licenses.  See the built release's
dependency_notices.json.  The trained model and any video datasets used in
the thesis must be reviewed for redistribution rights before publishing.
"""


def copy_file(relative: str) -> bool:
    src = ROOT / relative
    if not src.is_file():
        print(f"[warn] missing, skipped: {relative}")
        return False
    dst = EXPORT / relative
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def main() -> None:
    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    EXPORT.mkdir(parents=True)

    count = 0
    for group in (CODE_FILES, DOC_FILES, RELEASE_KIT_FILES):
        for relative in group:
            count += int(copy_file(relative))
    for pattern in REPORT_GLOBS:
        for src in sorted(ROOT.glob(pattern)):
            if src.is_file():
                dst = EXPORT / src.relative_to(ROOT)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                count += 1

    (EXPORT / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    (EXPORT / "LICENSE").write_text(LICENSE, encoding="utf-8")

    readme_src = KIT / "README.open_source.md"
    if readme_src.is_file():
        (EXPORT / "README.md").write_text(readme_src.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        (EXPORT / "README.md").write_text(
            (ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")

    print(json.dumps({
        "export_dir": str(EXPORT),
        "files_copied": count,
        "contains_thesis_or_personal_files": False,
        "contains_dataset_or_cache": False,
        "contains_venv": False,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
