"""Audit local fall datasets and create leakage-safe split manifests.

This stage does not copy, move, rename, or modify source dataset files. A
manifest is a table that tells later pose-extraction code which video belongs
to train, validation, or test.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import cv2


FIELDS = [
    "dataset",
    "sequence_id",
    "subject_id",
    "label",
    "label_id",
    "split",
    "video_path",
    "annotation_path",
    "fps",
    "frame_count",
    "duration_seconds",
    "width",
    "height",
    "readable",
]


def relative_path(path: Path, project_root: Path) -> str:
    """Return stable forward-slash paths for portable CSV manifests."""
    return path.resolve().relative_to(project_root.resolve()).as_posix()


def inspect_video(video_path: Path) -> Dict[str, object]:
    """Read video metadata and decode its first frame as an integrity check."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return {
            "fps": 0.0,
            "frame_count": 0,
            "duration_seconds": 0.0,
            "width": 0,
            "height": 0,
            "readable": False,
        }

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    decoded, _ = capture.read()
    capture.release()
    duration = frame_count / fps if fps > 0 else 0.0
    return {
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_seconds": round(duration, 3),
        "width": width,
        "height": height,
        "readable": bool(decoded and frame_count > 0),
    }


def split_one_class(
    rows: Sequence[Dict[str, object]], seed: int, train_ratio: float, val_ratio: float
) -> None:
    """Assign one class by complete video while keeping the split repeatable."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    train_end = int(len(shuffled) * train_ratio)
    val_end = train_end + int(len(shuffled) * val_ratio)
    for index, row in enumerate(shuffled):
        if index < train_end:
            row["split"] = "train"
        elif index < val_end:
            row["split"] = "val"
        else:
            row["split"] = "test"


def discover_ur_fall(
    project_root: Path, config: Dict[str, object]
) -> List[Dict[str, object]]:
    """Create one row for every UR-Fall camera-0 MP4 sequence."""
    dataset_root = project_root / "data" / "UR-Fall"
    pattern = re.compile(r"^(fall|adl)-(\d+)-cam0\.mp4$", re.IGNORECASE)
    rows: List[Dict[str, object]] = []

    for video_path in sorted(dataset_root.glob("*.mp4")):
        match = pattern.match(video_path.name)
        if not match:
            continue
        source_class, number = match.groups()
        label = "fall" if source_class.lower() == "fall" else "normal"
        annotation_name = (
            "urfall-cam0-falls.csv" if label == "fall" else "urfall-cam0-adls.csv"
        )
        annotation_path = dataset_root / annotation_name
        row: Dict[str, object] = {
            "dataset": "UR-Fall",
            "sequence_id": f"UR_{source_class.lower()}_{int(number):02d}",
            "subject_id": "unknown",
            "label": label,
            "label_id": 1 if label == "fall" else 0,
            "split": "",
            "video_path": relative_path(video_path, project_root),
            "annotation_path": (
                relative_path(annotation_path, project_root)
                if annotation_path.exists()
                else ""
            ),
        }
        row.update(inspect_video(video_path))
        rows.append(row)

    ur_config = config["ur_fall"]
    for class_index, label in enumerate(("normal", "fall")):
        class_rows = [row for row in rows if row["label"] == label]
        split_one_class(
            class_rows,
            seed=int(config["random_seed"]) + class_index,
            train_ratio=float(ur_config["train_ratio"]),
            val_ratio=float(ur_config["val_ratio"]),
        )
    return rows


def discover_gmdcsa24(
    project_root: Path, config: Dict[str, object]
) -> List[Dict[str, object]]:
    """Create GMDCSA24 rows and split them by subject identity."""
    dataset_root = project_root / "data" / "GMDCSA24"
    subject_pattern = re.compile(r"^Subject (\d+)$")
    split_by_subject: Dict[int, str] = {}
    gm_config = config["gmdcsa24"]
    for split in ("train", "val", "test"):
        for subject in gm_config[f"{split}_subjects"]:
            split_by_subject[int(subject)] = split

    rows: List[Dict[str, object]] = []
    for subject_dir in sorted(dataset_root.rglob("Subject *")):
        if not subject_dir.is_dir():
            continue
        match = subject_pattern.match(subject_dir.name)
        if not match:
            continue
        subject_number = int(match.group(1))
        if subject_number not in split_by_subject:
            raise ValueError(f"No split configured for {subject_dir.name}")

        for class_folder, label in (("ADL", "normal"), ("Fall", "fall")):
            annotation_path = subject_dir / f"{class_folder}.csv"
            for video_path in sorted((subject_dir / class_folder).glob("*.mp4")):
                clip_number = int(video_path.stem)
                row: Dict[str, object] = {
                    "dataset": "GMDCSA24",
                    "sequence_id": (
                        f"GM_S{subject_number:02d}_{label}_{clip_number:02d}"
                    ),
                    "subject_id": f"S{subject_number:02d}",
                    "label": label,
                    "label_id": 1 if label == "fall" else 0,
                    "split": split_by_subject[subject_number],
                    "video_path": relative_path(video_path, project_root),
                    "annotation_path": (
                        relative_path(annotation_path, project_root)
                        if annotation_path.exists()
                        else ""
                    ),
                }
                row.update(inspect_video(video_path))
                rows.append(row)
    return rows


def audit_up_fall(project_root: Path) -> Dict[str, object]:
    """Record why the current UP-Fall copy cannot enter the RGB manifests."""
    dataset_root = project_root / "data" / "UP-Fall"
    csv_files = list(dataset_root.rglob("*.csv"))
    visual_files = [
        path
        for pattern in ("*.mp4", "*.avi", "*.mov", "*.png", "*.jpg", "*.jpeg")
        for path in dataset_root.rglob(pattern)
    ]
    subjects = sorted(
        {
            int(match.group(1))
            for path in csv_files
            for match in [re.search(r"Subject_(\d+)", str(path))]
            if match
        }
    )
    return {
        "dataset": "UP-Fall",
        "local_csv_files": len(csv_files),
        "local_visual_files": len(visual_files),
        "subjects_found": subjects,
        "included_in_visual_manifests": bool(visual_files),
        "status": (
            "visual data found"
            if visual_files
            else "sensor-only preliminary copy; excluded from pose training"
        ),
    }


def validate_rows(rows: Sequence[Dict[str, object]]) -> None:
    """Fail early if a source clip leaks across splits or cannot be decoded."""
    if not rows:
        raise ValueError("No RGB videos were discovered")
    paths_by_split: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for row in rows:
        split = str(row["split"])
        if split not in paths_by_split:
            raise ValueError(f"Invalid split: {split}")
        path = str(row["video_path"])
        if any(path in values for name, values in paths_by_split.items() if name != split):
            raise ValueError(f"Data leakage detected for {path}")
        paths_by_split[split].add(path)
        if not row["readable"]:
            raise ValueError(f"Unreadable video: {path}")

    gm_subject_splits: Dict[str, set] = {}
    for row in rows:
        if row["dataset"] == "GMDCSA24":
            gm_subject_splits.setdefault(str(row["subject_id"]), set()).add(row["split"])
    leaked_subjects = {
        subject: splits for subject, splits in gm_subject_splits.items() if len(splits) != 1
    }
    if leaked_subjects:
        raise ValueError(f"GMDCSA24 subject leakage: {leaked_subjects}")


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: Sequence[Dict[str, object]], up_status: Dict[str, object]) -> Dict[str, object]:
    counts = Counter(
        (str(row["dataset"]), str(row["split"]), str(row["label"])) for row in rows
    )
    nested: Dict[str, Dict[str, Dict[str, int]]] = {}
    for (dataset, split, label), count in sorted(counts.items()):
        nested.setdefault(dataset, {}).setdefault(split, {})[label] = count
    return {
        "visual_video_count": len(rows),
        "all_videos_readable": all(bool(row["readable"]) for row in rows),
        "counts": nested,
        "up_fall": up_status,
    }


def write_outputs(
    output_dir: Path,
    ur_rows: Sequence[Dict[str, object]],
    gm_rows: Sequence[Dict[str, object]],
    up_status: Dict[str, object],
) -> Dict[str, object]:
    all_rows = list(ur_rows) + list(gm_rows)
    validate_rows(all_rows)

    for file_stem, dataset_rows in (("ur_fall", ur_rows), ("gmdcsa24", gm_rows)):
        write_csv(output_dir / f"{file_stem}_all.csv", dataset_rows)
        for split in ("train", "val", "test"):
            write_csv(
                output_dir / f"{file_stem}_{split}.csv",
                [row for row in dataset_rows if row["split"] == split],
            )

    for split in ("train", "val", "test"):
        write_csv(
            output_dir / f"merged_{split}.csv",
            [row for row in all_rows if row["split"] == split],
        )

    summary = summarize(all_rows, up_status)
    with (output_dir / "dataset_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=default_root)
    parser.add_argument(
        "--config",
        type=Path,
        default=default_root / "output" / "configs" / "dataset_split.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "output" / "dataset_splits",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    print("[1/4] Auditing UR-Fall videos...")
    ur_rows = discover_ur_fall(args.project_root, config)
    print(f"      found {len(ur_rows)} videos")
    print("[2/4] Auditing GMDCSA24 videos...")
    gm_rows = discover_gmdcsa24(args.project_root, config)
    print(f"      found {len(gm_rows)} videos")
    print("[3/4] Auditing local UP-Fall copy...")
    up_status = audit_up_fall(args.project_root)
    print(f"      {up_status['status']}")
    print("[4/4] Validating splits and writing manifests...")
    summary = write_outputs(args.output_dir, ur_rows, gm_rows, up_status)
    print(f"      wrote manifests to: {args.output_dir}")
    print(f"      visual videos: {summary['visual_video_count']}")
    print("      no video or GMDCSA24 subject leakage detected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
