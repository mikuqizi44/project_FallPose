"""Normalize pose caches and build labeled 32-frame temporal windows."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28

WINDOW_FIELDS = [
    "window_id",
    "dataset",
    "sequence_id",
    "subject_id",
    "split",
    "label",
    "label_id",
    "start_sample",
    "end_sample",
    "start_source_frame",
    "end_source_frame",
    "event_ratio",
    "pose_valid_ratio",
    "cache_path",
]


def interpolate_short_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill only bounded NaN runs no longer than max_gap."""
    filled = values.copy()
    time_steps = filled.shape[0]
    flattened = filled.reshape(time_steps, -1)
    for column_index in range(flattened.shape[1]):
        column = flattened[:, column_index]
        missing = np.isnan(column)
        position = 0
        while position < time_steps:
            if not missing[position]:
                position += 1
                continue
            start = position
            while position < time_steps and missing[position]:
                position += 1
            end = position
            gap = end - start
            if start > 0 and end < time_steps and gap <= max_gap:
                column[start:end] = np.linspace(
                    column[start - 1], column[end], gap + 2, dtype=np.float32
                )[1:-1]
        flattened[:, column_index] = column
    return flattened.reshape(filled.shape)


def safe_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return joint angle ABC normalized to [0, 1], or NaN."""
    if np.isnan(a).any() or np.isnan(b).any() or np.isnan(c).any():
        return float("nan")
    first = a - b
    second = c - b
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator < 1e-6:
        return float("nan")
    cosine = float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0))
    return math.acos(cosine) / math.pi


def finite_difference(values: np.ndarray, fps: float) -> np.ndarray:
    output = np.zeros_like(values, dtype=np.float32)
    if len(values) > 1:
        output[1:] = (values[1:] - values[:-1]) * fps
    output[~np.isfinite(output)] = 0.0
    return output


def feature_names() -> List[str]:
    names: List[str] = []
    for index in range(33):
        names.extend(
            [
                f"pose_{index:02d}_x",
                f"pose_{index:02d}_y",
                f"pose_{index:02d}_z",
                f"pose_{index:02d}_visibility",
            ]
        )
    names.extend(
        [
            "pose_valid",
            "torso_inclination",
            "bbox_aspect_ratio",
            "hip_center_x",
            "hip_center_y",
            "body_height",
            "left_hip_angle",
            "right_hip_angle",
            "left_knee_angle",
            "right_knee_angle",
            "hip_velocity_x",
            "hip_velocity_y",
            "shoulder_velocity_x",
            "shoulder_velocity_y",
            "hip_acceleration_x",
            "hip_acceleration_y",
            "shoulder_acceleration_x",
            "shoulder_acceleration_y",
        ]
    )
    return names


def build_frame_features(
    raw_landmarks: np.ndarray,
    pose_detected: np.ndarray,
    fps: float,
    max_gap: int,
    visibility_threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate, normalize and compute spatial/motion features."""
    landmarks = interpolate_short_gaps(raw_landmarks.astype(np.float32), max_gap)
    xyz = landmarks[:, :, :3]
    visibility = landmarks[:, :, 3]
    steps = landmarks.shape[0]
    normalized = np.full_like(xyz, np.nan, dtype=np.float32)
    geometry = np.full((steps, 9), np.nan, dtype=np.float32)
    hip_centers = np.full((steps, 2), np.nan, dtype=np.float32)
    shoulder_centers = np.full((steps, 2), np.nan, dtype=np.float32)
    usable_frames = np.zeros(steps, dtype=np.bool_)

    for frame_index in range(steps):
        points = xyz[frame_index]
        vis = visibility[frame_index]
        core = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
        if np.isnan(points[core]).any() or np.isnan(vis[core]).any():
            continue
        if float(np.min(vis[core])) < visibility_threshold:
            continue

        hip = (points[LEFT_HIP] + points[RIGHT_HIP]) / 2.0
        shoulder = (points[LEFT_SHOULDER] + points[RIGHT_SHOULDER]) / 2.0
        shoulder_width = float(
            np.linalg.norm(points[LEFT_SHOULDER, :2] - points[RIGHT_SHOULDER, :2])
        )
        torso_length = float(np.linalg.norm(shoulder[:2] - hip[:2]))
        scale = max(shoulder_width, torso_length, 1e-4)
        normalized[frame_index] = (points - hip) / scale
        hip_centers[frame_index] = hip[:2]
        shoulder_centers[frame_index] = shoulder[:2]

        torso_vector = shoulder[:2] - hip[:2]
        torso_inclination = math.atan2(
            abs(float(torso_vector[0])), abs(float(torso_vector[1])) + 1e-8
        ) / (math.pi / 2.0)
        visible_points = points[(vis >= visibility_threshold) & np.isfinite(points).all(axis=1)]
        if len(visible_points) >= 2:
            width = float(np.ptp(visible_points[:, 0]))
            height = float(np.ptp(visible_points[:, 1]))
            aspect = width / max(height, 1e-4)
        else:
            height, aspect = float("nan"), float("nan")

        geometry[frame_index] = [
            torso_inclination,
            aspect,
            float(hip[0]),
            float(hip[1]),
            height,
            safe_angle(points[LEFT_SHOULDER], points[LEFT_HIP], points[LEFT_KNEE]),
            safe_angle(points[RIGHT_SHOULDER], points[RIGHT_HIP], points[RIGHT_KNEE]),
            safe_angle(points[LEFT_HIP], points[LEFT_KNEE], points[LEFT_ANKLE]),
            safe_angle(points[RIGHT_HIP], points[RIGHT_KNEE], points[RIGHT_ANKLE]),
        ]
        usable_frames[frame_index] = True

    hip_velocity = finite_difference(hip_centers, fps)
    shoulder_velocity = finite_difference(shoulder_centers, fps)
    hip_acceleration = finite_difference(hip_velocity, fps)
    shoulder_acceleration = finite_difference(shoulder_velocity, fps)
    motion = np.concatenate(
        [hip_velocity, shoulder_velocity, hip_acceleration, shoulder_acceleration], axis=1
    )

    visibility_clean = np.nan_to_num(visibility, nan=0.0).clip(0.0, 1.0)
    pose_features = np.concatenate([normalized, visibility_clean[:, :, None]], axis=2)
    pose_features = np.nan_to_num(pose_features, nan=0.0, posinf=0.0, neginf=0.0)
    geometry = np.nan_to_num(geometry, nan=0.0, posinf=0.0, neginf=0.0)
    features = np.concatenate(
        [
            pose_features.reshape(steps, -1),
            usable_frames[:, None].astype(np.float32),
            geometry,
            motion,
        ],
        axis=1,
    ).astype(np.float32)
    return features, usable_frames & pose_detected.astype(bool)


def load_ur_states(annotation_path: Path, sequence_id: str) -> Dict[int, int]:
    prefix = sequence_id.replace("UR_", "").replace("_", "-")
    states: Dict[int, int] = {}
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if len(row) >= 3 and row[0].lower() == prefix.lower():
                states[int(row[1])] = int(row[2])
    return states


def parse_gm_fall_interval(annotation_path: Path, video_name: str) -> Tuple[float, float]:
    with annotation_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle)
        next(rows, None)
        for row in rows:
            if not row or row[0].strip() != video_name:
                continue
            # Some descriptions contain unquoted commas. The class intervals
            # remain the last CSV field even when the middle columns shift.
            text = row[-1].strip()
            match = re.search(
                r"Fall(?:ing)?[^\[]*\[\s*([0-9.]+)\s*(?:to\s*)?([0-9.]+)\s*\]",
                text,
                flags=re.IGNORECASE,
            )
            if not match:
                raise ValueError(f"Cannot parse Falling interval: {annotation_path} {video_name}")
            return float(match.group(1)), float(match.group(2))
    raise ValueError(f"Video label row not found: {annotation_path} {video_name}")


def event_mask_for_sequence(
    row: Dict[str, str],
    project_root: Path,
    source_indices: np.ndarray,
    timestamps_ms: np.ndarray,
) -> np.ndarray:
    if row["label"] == "normal":
        return np.zeros(len(source_indices), dtype=np.bool_)
    annotation_path = project_root / row["annotation_path"]
    if row["dataset"] == "UR-Fall":
        states = load_ur_states(annotation_path, row["sequence_id"])
        if not states:
            raise ValueError(f"No UR frame labels for {row['sequence_id']}")
        # UR frame numbers in the official CSV are one-based.
        return np.asarray(
            [states.get(int(frame) + 1, -1) >= 0 for frame in source_indices],
            dtype=np.bool_,
        )
    if row["dataset"] == "GMDCSA24":
        start, end = parse_gm_fall_interval(
            annotation_path, Path(row["video_path"]).name
        )
        seconds = timestamps_ms / 1000.0
        return (seconds >= start) & (seconds <= end)
    raise ValueError(f"Unsupported dataset: {row['dataset']}")


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def build_split(
    split: str,
    manifest_rows: Sequence[Dict[str, str]],
    cache_rows: Dict[str, Dict[str, str]],
    project_root: Path,
    output_dir: Path,
    config: Dict[str, object],
    limit: Optional[int] = None,
) -> Dict[str, object]:
    windows: List[np.ndarray] = []
    labels: List[int] = []
    metadata: List[Dict[str, object]] = []
    discarded_quality = 0
    discarded_ambiguous = 0
    short_sequences = 0
    selected_rows = list(manifest_rows[:limit] if limit is not None else manifest_rows)

    for row in selected_rows:
        cache_row = cache_rows.get(row["sequence_id"])
        if cache_row is None:
            raise ValueError(f"Missing pose cache index row: {row['sequence_id']}")
        cache_path = project_root / cache_row["cache_path"]
        with np.load(cache_path) as cache:
            raw = cache["landmarks"]
            source_indices = cache["source_frame_indices"]
            timestamps_ms = cache["timestamps_ms"]
            pose_detected = cache["pose_detected"]
        features, usable = build_frame_features(
            raw,
            pose_detected,
            float(config["target_fps"]),
            int(config["max_interpolation_gap"]),
            float(config["visibility_threshold"]),
        )
        events = event_mask_for_sequence(
            row, project_root, source_indices, timestamps_ms
        )
        window_size = int(config["window_size"])
        stride = int(config["window_stride"])
        if len(features) < window_size:
            short_sequences += 1
            continue

        for start in range(0, len(features) - window_size + 1, stride):
            end = start + window_size
            valid_ratio = float(np.mean(usable[start:end]))
            if valid_ratio < float(config["min_window_pose_ratio"]):
                discarded_quality += 1
                continue
            event_ratio = float(np.mean(events[start:end]))
            if event_ratio == 0.0:
                label_id = 0
            elif event_ratio >= float(config["positive_event_ratio"]):
                label_id = 1
            else:
                discarded_ambiguous += 1
                continue

            window_id = f"{row['sequence_id']}_{start:05d}_{end:05d}"
            windows.append(features[start:end])
            labels.append(label_id)
            metadata.append(
                {
                    "window_id": window_id,
                    "dataset": row["dataset"],
                    "sequence_id": row["sequence_id"],
                    "subject_id": row["subject_id"],
                    "split": split,
                    "label": "fall" if label_id else "normal",
                    "label_id": label_id,
                    "start_sample": start,
                    "end_sample": end - 1,
                    "start_source_frame": int(source_indices[start]),
                    "end_source_frame": int(source_indices[end - 1]),
                    "event_ratio": round(event_ratio, 4),
                    "pose_valid_ratio": round(valid_ratio, 4),
                    "cache_path": cache_row["cache_path"],
                }
            )

    if not windows:
        raise ValueError(f"No usable windows produced for split {split}")
    x = np.stack(windows).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / f"{split}_windows.npz",
        x=x,
        y=y,
        window_ids=np.asarray([row["window_id"] for row in metadata]),
    )
    with (output_dir / f"{split}_windows.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=WINDOW_FIELDS)
        writer.writeheader()
        writer.writerows(metadata)
    return {
        "sequences": len(selected_rows),
        "windows": len(windows),
        "normal_windows": int(np.sum(y == 0)),
        "fall_windows": int(np.sum(y == 1)),
        "discarded_quality": discarded_quality,
        "discarded_ambiguous": discarded_ambiguous,
        "short_sequences": short_sequences,
        "shape": list(x.shape),
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=project_root)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val", "test"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--window-size",
        type=int,
        default=None,
        help="Override configs/temporal_features.json for a window-length ablation.",
    )
    parser.add_argument(
        "--window-stride",
        type=int,
        default=None,
        help="Override configs/temporal_features.json for a window-length ablation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "output" / "temporal_windows",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with (args.project_root / "output" / "configs" / "temporal_features.json").open(
        "r", encoding="utf-8"
    ) as handle:
        config = json.load(handle)
    if args.window_size is not None:
        config["window_size"] = args.window_size
    if args.window_stride is not None:
        config["window_stride"] = args.window_stride
    cache_index_rows = read_rows(
        args.project_root / "output" / "pose_cache" / "pose_cache_index.csv"
    )
    cache_rows = {row["sequence_id"]: row for row in cache_index_rows}
    names = feature_names()
    summary: Dict[str, object] = {
        "feature_count": len(names),
        "window_size": int(config["window_size"]),
        "window_stride": int(config["window_stride"]),
        "splits": {},
    }

    for split in args.splits:
        manifest = read_rows(
            args.project_root / "output" / "dataset_splits" / f"merged_{split}.csv"
        )
        split_summary = build_split(
            split,
            manifest,
            cache_rows,
            args.project_root,
            args.output_dir,
            config,
            args.limit,
        )
        summary["splits"][split] = split_summary
        print(
            f"{split}: windows={split_summary['windows']} "
            f"normal={split_summary['normal_windows']} "
            f"fall={split_summary['fall_windows']} shape={split_summary['shape']}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "feature_names.json").open("w", encoding="utf-8") as handle:
        json.dump(names, handle, ensure_ascii=False, indent=2)
    with (args.output_dir / "window_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"feature_count: {len(names)}")
    print(f"output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
