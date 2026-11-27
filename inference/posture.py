"""Posture summaries used by validation calibration and live alarms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


def load_feature_indices(output_root: Path) -> Dict[str, int]:
    names = json.loads(
        (output_root / "temporal_windows" / "feature_names.json").read_text(
            encoding="utf-8"
        )
    )
    return {
        name: names.index(name)
        for name in ("pose_valid", "torso_inclination", "hip_center_y")
    }


def posture_summary(window: np.ndarray, indices: Dict[str, int]) -> Tuple[float, float]:
    """Return robust high torso inclination and low-position hip scores."""
    valid = window[:, indices["pose_valid"]] > 0.5
    if not np.any(valid):
        return 0.0, 0.0
    torso = window[valid, indices["torso_inclination"]]
    hip_y = window[valid, indices["hip_center_y"]]
    return float(np.quantile(torso, 0.75)), float(np.quantile(hip_y, 0.75))


def posture_ok(
    window: np.ndarray,
    indices: Dict[str, int],
    torso_threshold: float,
    hip_y_threshold: float,
) -> Tuple[bool, float, float]:
    torso, hip_y = posture_summary(window, indices)
    return torso >= torso_threshold and hip_y >= hip_y_threshold, torso, hip_y
