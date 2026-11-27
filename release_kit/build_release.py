"""One-command builder for the lightweight, portable FallPose release.

Usage (from output/):
    .venv\\Scripts\\python.exe release_kit\\build_release.py            # full build
    .venv\\Scripts\\python.exe release_kit\\build_release.py --verify-only

What it does:
  1. Preflight: check frozen resources, selected model, thresholds exist.
  2. Build a fresh PyInstaller onedir bundle using release_kit/FallPose.spec.
  3. Stage a MINIMAL release folder (whitelist) -- no theses, no datasets,
     no experiment archives, no venv, no training-only caches.
  4. Verify source results identical to the bundled resources by sha256.
  5. Zip the release folder into a single portable archive.

The design deliberately avoids the legacy packaging/ kit so the deployed
BiLSTM-Attention model and the redesigned UI can never be skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

KIT = Path(__file__).resolve().parent
ROOT = KIT.parent
BUILD = ROOT / "build" / "release_kit"
DIST = ROOT / "releases" / "FallPose"
ARCHIVE = ROOT / "releases" / "FallPose-Windows-x64-portable.zip"

# Runtime resources that MUST be inside _MEIPASS/output (mirrors the .spec datas).
BUNDLED_RESOURCES = (
    "configs/pose_extraction.json",
    "configs/temporal_features.json",
    "deployment/selected_model.json",
    "deployment/alarm_thresholds.json",
    "temporal_windows/feature_names.json",
    "experiments/main_attention/best_attention_v2.pt",
)

# Source files copied into the release's reproducible source snapshot.
SOURCE_FILES = (
    "runtime_paths.py",
    "requirements.txt", "requirements-py38.txt", "environment.yml",
    "app/__init__.py", "app/realtime_app.py",
    "inference/__init__.py", "inference/alarm_state_machine.py",
    "inference/model_runtime.py", "inference/posture.py",
    "models/__init__.py", "models/sequence_models.py",
    "data_pipeline/__init__.py", "data_pipeline/build_temporal_windows.py",
    "data_pipeline/mediapipe_runtime.py",
    "training/__init__.py", "training/training_utils.py",
    "configs/pose_extraction.json", "configs/temporal_features.json",
    "deployment/selected_model.json", "deployment/alarm_thresholds.json",
    "temporal_windows/feature_names.json",
    "experiments/main_attention/best_attention_v2.pt",
)

# Documentation shipped with the portable app (technical only, no personal files).
DOC_FILES = (
    ("docs/便携版使用与构建.md", "使用说明.md"),
)

COMPONENTS = (
    "mediapipe", "numpy", "opencv-contrib-python", "torch", "PyQt5",
    "PyQt5-Qt5", "PyQt5-sip", "protobuf", "matplotlib", "scipy", "pillow",
    "attrs", "absl-py", "sounddevice", "cffi", "pycparser", "packaging",
    "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing",
    "python-dateutil", "six", "sympy", "mpmath", "filelock", "fsspec",
    "networkx", "jinja2", "MarkupSafe", "typing-extensions",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(message: str) -> None:
    print(f"[release] {message}", flush=True)


def preflight() -> dict:
    log("preflight: checking selected model and runtime resources")
    selection = json.loads((ROOT / "deployment" / "selected_model.json").read_text(encoding="utf-8"))
    thresholds = json.loads((ROOT / "deployment" / "alarm_thresholds.json").read_text(encoding="utf-8"))
    assert selection["run_name"] == "main_attention", "deployed model is not the selected BiLSTM-Attention"
    assert thresholds["model_run"] == selection["run_name"], "threshold/model mismatch"
    assert thresholds["test_set_used"] is False, "thresholds must be validation-only"
    for relative in BUNDLED_RESOURCES:
        path = ROOT / relative
        if not path.is_file():
            raise SystemExit(f"missing runtime resource: {relative}")
    log(f"preflight OK: model={selection['model_name']} run={selection['run_name']} "
        f"threshold={thresholds['probability_threshold']}")
    return {"selection": selection, "thresholds": thresholds}


def ascii_build_root() -> Path:
    """Return an ASCII-only alias to ROOT for Qt/PyInstaller on CJK paths."""
    if all(ord(char) < 128 for char in str(ROOT)):
        return ROOT
    alias = Path(tempfile.gettempdir()) / "fallpose_release_root"
    target = str(ROOT)
    if alias.exists():
        # Windows junctions are reported via os.readlink with a '\\?\' prefix.
        # Strip it and compare case-insensitively before rejecting.
        current = None
        try:
            current = os.readlink(alias)
        except OSError:
            pass
        normalized = current.replace("\\\\?\\", "") if current else ""
        if current and os.path.normcase(os.path.normpath(normalized)) == os.path.normcase(os.path.normpath(target)):
            return alias
        raise SystemExit(f"build alias {alias} exists but does not point to {target} (got {current})")
    completed = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(alias), target],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    if completed.returncode != 0:
        raise SystemExit(f"failed to create ASCII build junction at {alias}")
    return alias


def run_pyinstaller(build_root: Path) -> None:
    log("building PyInstaller onedir bundle (this takes several minutes)")
    spec = build_root / "release_kit" / "FallPose.spec"
    # PyQt5's build hook resolves Qt5/ from sys.prefix.  If the interpreter is
    # launched from the CJK project path, that path becomes '??-???????' and
    # the hook fails with WinError 123.  Launch Python from the ASCII junction
    # instead so sys.prefix / site-packages are ASCII throughout analysis.
    python = Path(sys.executable)
    if build_root != ROOT:
        python = build_root / python.relative_to(ROOT)
    if not python.is_file():
        raise SystemExit(f"interpreter not found under build alias: {python}")
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # COLLECT(name="FallPose") appends a 'FallPose' folder to distpath, so
    # distpath must be the releases/ parent -- not releases/FallPose itself.
    command = [
        str(python), "-m", "PyInstaller", "--noconfirm", "--clean",
        "--distpath", str(DIST.parent), "--workpath", str(BUILD),
        str(spec),
    ]
    log(f"launching builder via ASCII interpreter: {python}")
    completed = subprocess.run(command, cwd=str(build_root), env=env)
    if completed.returncode != 0:
        raise SystemExit("PyInstaller build failed")
    # Onedir COLLECT may produce <distpath>/FallPose/FallPose.exe when distpath
    # already ends in FallPose.  Flatten one nesting level if present.
    nested = DIST / "FallPose"
    if nested.is_dir() and (nested / "FallPose.exe").is_file():
        for item in nested.iterdir():
            target = DIST / item.name
            if target.exists():
                if target.is_dir():
                    shutil.rmtree(target)
                else:
                    target.unlink()
            item.rename(target)
        nested.rmdir()
        log("flattened nested COLLECT output")
    if not (DIST / "FallPose.exe").is_file():
        raise SystemExit("expected FallPose.exe was not produced")
    log("PyInstaller bundle OK")


def copy_dependency_notices() -> None:
    notices = []
    license_root = DIST / "third_party_licenses"
    for name in COMPONENTS:
        try:
            distribution = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        copied = []
        for item in distribution.files or ():
            if item.name.upper().startswith(("LICENSE", "COPYING", "NOTICE")):
                source = Path(distribution.locate_file(item))
                if source.is_file():
                    destination = license_root / name / Path(*item.parts)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
                    copied.append(str(destination.relative_to(DIST)))
        notices.append({
            "name": name, "version": distribution.version,
            "license_metadata": distribution.metadata.get("License", "not provided"),
            "copied_license_files": copied,
        })
    (DIST / "dependency_notices.json").write_text(json.dumps({
        "scope": "Runtime dependency inventory; not an exhaustive legal review.",
        "public_distribution": "Review project license and PyQt license before publishing.",
        "components": notices,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def stage_release(build_root: Path, info: dict) -> None:
    log("staging lightweight release folder")
    source = DIST / "source" / "output"
    for relative in SOURCE_FILES:
        src = build_root / relative if build_root != ROOT else ROOT / relative
        destination = source / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, destination)

    for relative, target_name in DOC_FILES:
        src = ROOT / relative
        if src.is_file():
            shutil.copy2(src, DIST / target_name)

    copy_dependency_notices()

    internal = DIST / "_internal" / "output"
    resource_hashes = {}
    for relative in BUNDLED_RESOURCES:
        bundled = internal / relative
        original = ROOT / relative
        if not bundled.is_file():
            raise SystemExit(f"bundled resource missing: {relative}")
        if digest(bundled) != digest(original):
            raise SystemExit(f"bundled resource differs from source: {relative}")
        resource_hashes[relative] = digest(bundled)

    manifest = {
        "name": "FallPose", "version": "1.0.0", "format": "Windows x64 CPU / onedir",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "exe_sha256": digest(DIST / "FallPose.exe"),
        "deployed_model": info["selection"]["model_name"],
        "deployed_run": info["selection"]["run_name"],
        "probability_threshold": info["thresholds"]["probability_threshold"],
        "resources_sha256": resource_hashes,
        "includes_training_data": False,
        "includes_thesis_or_personal_files": False,
        "includes_event_logs": False,
    }
    (DIST / "release_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    log("staging OK: no datasets, theses, experiment archives, or venv")


def make_archive() -> None:
    log(f"creating portable archive: {ARCHIVE.name}")
    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as handle:
        for path in sorted(DIST.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(DIST.parent))
    size_mb = ARCHIVE.stat().st_size / (1024 * 1024)
    log(f"archive OK: {size_mb:.1f} MB")


def verify_only() -> None:
    manifest = json.loads((DIST / "release_manifest.json").read_text(encoding="utf-8"))
    internal = DIST / "_internal" / "output"
    problems = []
    for relative, expected in manifest["resources_sha256"].items():
        path = internal / relative
        if not path.is_file() or digest(path) != expected:
            problems.append(relative)
    if digest(DIST / "FallPose.exe") != manifest["exe_sha256"]:
        problems.append("FallPose.exe")
    print(json.dumps({
        "passed": not problems, "problems": problems,
        "model": manifest["deployed_model"], "run": manifest["deployed_run"],
    }, indent=2))
    if problems:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--stage-only", action="store_true",
                        help="Skip PyInstaller; stage/verify/zip from an existing build.")
    args = parser.parse_args()
    if args.verify_only:
        verify_only()
        return
    info = preflight()
    if args.stage_only:
        # Flatten nested COLLECT output if present, then reuse the built EXE.
        nested = DIST / "FallPose"
        if nested.is_dir() and (nested / "FallPose.exe").is_file():
            for item in nested.iterdir():
                target = DIST / item.name
                if target.exists():
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                item.rename(target)
            nested.rmdir()
            log("flattened nested COLLECT output")
        if not (DIST / "FallPose.exe").is_file():
            raise SystemExit("no built FallPose.exe found for --stage-only")
        log("reusing existing PyInstaller bundle")
        stage_release(ROOT, info)
        make_archive()
        verify_only()
        log("DONE")
        return
    build_root = ascii_build_root()
    # Archive any previous release instead of bulk-deleting it.  This keeps a
    # rollback copy and avoids destructive removal of a large tree.
    if DIST.exists():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_dir = DIST.with_name(f"{DIST.name}_legacy_{stamp}")
        DIST.rename(archive_dir)
        log(f"previous release archived to {archive_dir.name}")
    DIST.parent.mkdir(parents=True, exist_ok=True)
    run_pyinstaller(build_root)
    stage_release(build_root, info)
    make_archive()
    verify_only()
    log("DONE")


if __name__ == "__main__":
    main()
