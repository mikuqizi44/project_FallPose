# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the FallPose standalone Windows build.

Kept separate from the legacy ``packaging/`` kit so a rebuild can never
silently fall back to the retired BiLSTM_seed44 assets.  The datas below are
the ONLY non-code resources the frozen app needs, resolved relative to the
spec file so the build is independent of the current working directory.
"""
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

# SPECPATH is the directory containing this .spec (release_kit/).
kit = Path(SPECPATH)
root = kit.parent  # output/

datas = collect_data_files("mediapipe")
# Runtime resources required by runtime_paths.resource_root() -> <_MEIPASS>/output
datas += [
    (str(root / "configs" / "pose_extraction.json"), "output/configs"),
    (str(root / "configs" / "temporal_features.json"), "output/configs"),
    (str(root / "deployment" / "selected_model.json"), "output/deployment"),
    (str(root / "deployment" / "alarm_thresholds.json"), "output/deployment"),
    (str(root / "temporal_windows" / "feature_names.json"), "output/temporal_windows"),
    # Newly deployed BiLSTM-Attention (seed42) selected by experiment 1.
    (str(root / "experiments" / "main_attention" / "best_attention_v2.pt"),
     "output/experiments/main_attention"),
]

a = Analysis(
    [str(kit / "entry.py")],
    pathex=[str(root)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "mediapipe.python.solutions.pose",
        "PyQt5.sip",
    ],
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
    runtime_hooks=[],
    # Training-only packages are excluded to keep the bundle small.  sklearn /
    # pandas are imported only by training & evaluation scripts, never by the
    # inference runtime (verified via the runtime dependency graph).
    excludes=["jax", "jaxlib", "tensorflow", "torchvision", "torchaudio",
              "pytest", "pandas", "sklearn", "seaborn", "IPython", "jupyter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [], exclude_binaries=True, name="FallPose",
    debug=False, bootloader_ignore_signals=False, strip=False, upx=False,
    console=False, disable_windowed_traceback=False,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="FallPose")
