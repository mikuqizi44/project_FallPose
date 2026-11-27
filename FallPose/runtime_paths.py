"""Separate bundled read-only resources from per-user writable files."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def resource_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "output"
    return Path(__file__).resolve().parent


def resolve_checkpoint(relative_path: str) -> Path:
    parts = Path(relative_path).parts
    if Path(relative_path).is_absolute() or ".." in parts:
        raise ValueError("Checkpoint must be a relative bundled resource")
    if parts and parts[0] == "output":
        parts = parts[1:]
    return resource_root().joinpath(*parts)


def user_data_root() -> Path:
    override = os.environ.get("FALLPOSE_DATA_DIR")
    if override:
        result = Path(override).resolve()
    elif getattr(sys, "frozen", False):
        result = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FallPose"
    else:
        result = resource_root()
    result.mkdir(parents=True, exist_ok=True)
    return result
