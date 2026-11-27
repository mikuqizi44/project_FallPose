"""Extract 15 FPS MediaPipe landmarks from dataset manifest videos."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import cv2
import numpy as np

try:
    from .mediapipe_runtime import prepare_mediapipe_import
except ImportError:
    from mediapipe_runtime import prepare_mediapipe_import

prepare_mediapipe_import()
import mediapipe as mp


INDEX_FIELDS = [
    "dataset",
    "sequence_id",
    "subject_id",
    "label",
    "label_id",
    "split",
    "video_path",
    "cache_path",
    "source_fps",
    "target_fps",
    "source_frames",
    "sampled_frames",
    "detected_frames",
    "valid_pose_ratio",
    "status",
    "error",
]


def is_ur_side_by_side(dataset: str, width: int) -> bool:
    return dataset == "UR-Fall" and width == 640


def extract_video(
    video_path: Path,
    dataset: str,
    cache_path: Path,
    target_fps: float,
    pose_config: Dict[str, object],
) -> Dict[str, object]:
    """Extract sampled landmarks and write one compressed cache file."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    source_fps = float(capture.get(cv2.CAP_PROP_FPS)) or target_fps
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    crop_right = is_ur_side_by_side(dataset, width)
    sample_period = 1.0 / target_fps
    next_sample_time = 0.0
    source_index = 0
    sampled_indices: List[int] = []
    timestamps_ms: List[float] = []
    landmark_frames: List[np.ndarray] = []
    detected_flags: List[bool] = []

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=int(pose_config["model_complexity"]),
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=float(pose_config["min_detection_confidence"]),
        min_tracking_confidence=float(pose_config["min_tracking_confidence"]),
    )
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp_seconds = source_index / source_fps
            if timestamp_seconds + 1e-9 < next_sample_time:
                source_index += 1
                continue
            while next_sample_time <= timestamp_seconds + 1e-9:
                next_sample_time += sample_period

            if crop_right:
                frame = frame[:, width // 2 :]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = pose.process(rgb)
            values = np.full((33, 4), np.nan, dtype=np.float32)
            detected = result.pose_landmarks is not None
            if detected:
                for index, point in enumerate(result.pose_landmarks.landmark):
                    values[index] = (point.x, point.y, point.z, point.visibility)

            sampled_indices.append(source_index)
            timestamps_ms.append(timestamp_seconds * 1000.0)
            landmark_frames.append(values)
            detected_flags.append(detected)
            source_index += 1
    finally:
        pose.close()
        capture.release()

    if not landmark_frames:
        raise RuntimeError(f"No frames sampled from video: {video_path}")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        landmarks=np.stack(landmark_frames),
        source_frame_indices=np.asarray(sampled_indices, dtype=np.int32),
        timestamps_ms=np.asarray(timestamps_ms, dtype=np.float32),
        pose_detected=np.asarray(detected_flags, dtype=np.bool_),
        source_fps=np.asarray(source_fps, dtype=np.float32),
        target_fps=np.asarray(target_fps, dtype=np.float32),
        cropped_right_rgb=np.asarray(crop_right, dtype=np.bool_),
    )
    detected_count = int(np.count_nonzero(detected_flags))
    return {
        "source_fps": round(source_fps, 3),
        "target_fps": target_fps,
        "source_frames": source_frames,
        "sampled_frames": len(sampled_indices),
        "detected_frames": detected_count,
        "valid_pose_ratio": round(detected_count / len(sampled_indices), 4),
    }


def read_manifest_rows(manifest_paths: Iterable[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in manifest_paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def write_index(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def cache_statistics(cache_path: Path, source_frames: object) -> Dict[str, object]:
    with np.load(cache_path) as cache:
        detected = cache["pose_detected"]
        sampled = int(detected.shape[0])
        detected_count = int(np.count_nonzero(detected))
        return {
            "source_fps": round(float(cache["source_fps"]), 3),
            "target_fps": round(float(cache["target_fps"]), 3),
            "source_frames": source_frames,
            "sampled_frames": sampled,
            "detected_frames": detected_count,
            "valid_pose_ratio": round(detected_count / sampled, 4) if sampled else 0.0,
        }


def process_rows(
    rows: Sequence[Dict[str, str]],
    project_root: Path,
    output_root: Path,
    config: Dict[str, object],
    overwrite: bool,
) -> List[Dict[str, object]]:
    index_rows: List[Dict[str, object]] = []
    total = len(rows)
    for position, row in enumerate(rows, start=1):
        safe_dataset = row["dataset"].lower().replace("-", "_")
        cache_path = output_root / safe_dataset / row["split"] / f"{row['sequence_id']}.npz"
        video_path = project_root / row["video_path"]
        status = "created"
        error = ""
        try:
            if cache_path.exists() and not overwrite:
                stats = cache_statistics(cache_path, row.get("frame_count", ""))
                status = "existing"
            else:
                stats = extract_video(
                    video_path,
                    row["dataset"],
                    cache_path,
                    float(config["target_fps"]),
                    config,
                )
        except Exception as exc:
            stats = {
                "source_fps": row.get("fps", ""),
                "target_fps": config["target_fps"],
                "source_frames": row.get("frame_count", ""),
                "sampled_frames": 0,
                "detected_frames": 0,
                "valid_pose_ratio": 0.0,
            }
            status = "failed"
            error = str(exc)

        index_row: Dict[str, object] = {
            **{key: row[key] for key in ("dataset", "sequence_id", "subject_id", "label", "label_id", "split", "video_path")},
            "cache_path": cache_path.resolve().relative_to(project_root.resolve()).as_posix(),
            **stats,
            "status": status,
            "error": error,
        }
        index_rows.append(index_row)
        print(
            f"[{position:03d}/{total:03d}] {row['sequence_id']} "
            f"status={status} valid={stats['valid_pose_ratio']}"
        )
    return index_rows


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
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--output-root", type=Path, default=project_root / "output" / "pose_cache"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.project_root / "output" / "configs" / "pose_extraction.json"
    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    manifest_paths = [
        args.project_root / "output" / "dataset_splits" / f"merged_{split}.csv"
        for split in args.splits
    ]
    rows = read_manifest_rows(manifest_paths)
    if args.limit is not None:
        rows = rows[: args.limit]
    index_rows = process_rows(rows, args.project_root, args.output_root, config, args.overwrite)
    index_path = args.output_root / "pose_cache_index.csv"
    write_index(index_path, index_rows)
    failed = sum(row["status"] == "failed" for row in index_rows)
    print(f"index: {index_path}")
    print(f"processed: {len(index_rows)}, failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
