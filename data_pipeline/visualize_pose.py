"""Run MediaPipe Pose on one video and save an annotated preview plus CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

try:
    from .mediapipe_runtime import prepare_mediapipe_import
except ImportError:
    from mediapipe_runtime import prepare_mediapipe_import


prepare_mediapipe_import()
import mediapipe as mp


def build_fieldnames() -> list[str]:
    fields = ["frame_index", "timestamp_ms", "pose_detected"]
    for index in range(33):
        fields.extend(
            [
                f"landmark_{index:02d}_x",
                f"landmark_{index:02d}_y",
                f"landmark_{index:02d}_z",
                f"landmark_{index:02d}_visibility",
            ]
        )
    return fields


def landmark_row(frame_index: int, timestamp_ms: float, results) -> dict[str, object]:
    row: dict[str, object] = {
        "frame_index": frame_index,
        "timestamp_ms": round(timestamp_ms, 3),
        "pose_detected": int(results.pose_landmarks is not None),
    }
    landmarks = results.pose_landmarks.landmark if results.pose_landmarks else None
    for index in range(33):
        point = landmarks[index] if landmarks else None
        row[f"landmark_{index:02d}_x"] = round(point.x, 6) if point else ""
        row[f"landmark_{index:02d}_y"] = round(point.y, 6) if point else ""
        row[f"landmark_{index:02d}_z"] = round(point.z, 6) if point else ""
        row[f"landmark_{index:02d}_visibility"] = (
            round(point.visibility, 6) if point else ""
        )
    return row


def run(
    input_path: Path,
    output_dir: Path,
    max_frames: int | None = None,
    crop_right_half: bool | None = None,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(input_path))
    if not video.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps = float(video.get(cv2.CAP_PROP_FPS)) or 30.0
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if crop_right_half is None:
        # UR-Fall cam0 stores depth and RGB side by side at 640x240.
        crop_right_half = input_path.parent.name.lower() == "ur-fall" and width == 640
    output_width = width // 2 if crop_right_half else width
    stem = input_path.stem
    annotated_path = output_dir / f"{stem}_pose.mp4"
    preview_path = output_dir / f"{stem}_pose_first_frame.jpg"
    csv_path = output_dir / f"{stem}_pose.csv"

    writer = cv2.VideoWriter(
        str(annotated_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (output_width, height),
    )
    if not writer.isOpened():
        video.release()
        raise RuntimeError(f"Cannot create output video: {annotated_path}")

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    drawing = mp.solutions.drawing_utils
    drawing_styles = mp.solutions.drawing_styles
    fields = build_fieldnames()
    detected_frames = 0
    processed_frames = 0

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=fields)
        csv_writer.writeheader()
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if crop_right_half:
                    frame = frame[:, width // 2 :]
                frame_index = processed_frames
                timestamp_ms = frame_index * 1000.0 / fps
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True

                annotated = frame.copy()
                if results.pose_landmarks:
                    detected_frames += 1
                    drawing.draw_landmarks(
                        annotated,
                        results.pose_landmarks,
                        mp.solutions.pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
                    )
                cv2.putText(
                    annotated,
                    f"frame={frame_index} pose={bool(results.pose_landmarks)}",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 220, 0) if results.pose_landmarks else (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(annotated)
                if processed_frames == 0:
                    encoded_ok, encoded = cv2.imencode(".jpg", annotated)
                    if encoded_ok:
                        preview_path.write_bytes(encoded.tobytes())
                csv_writer.writerow(landmark_row(frame_index, timestamp_ms, results))
                processed_frames += 1
                if max_frames is not None and processed_frames >= max_frames:
                    break
        finally:
            pose.close()
            writer.release()
            video.release()

    return {
        "input": str(input_path),
        "annotated_video": str(annotated_path),
        "preview_image": str(preview_path),
        "landmark_csv": str(csv_path),
        "fps": round(fps, 3),
        "source_frame_count": frame_count,
        "processed_frames": processed_frames,
        "detected_frames": detected_frames,
        "valid_pose_ratio": round(detected_frames / processed_frames, 4)
        if processed_frames
        else 0.0,
    }


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "data" / "UR-Fall" / "adl-01-cam0.mp4",
        help="Input RGB video path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "output" / "pose_demo",
        help="Directory for annotated video, preview image, and landmarks CSV.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit for a quick debug run.",
    )
    parser.add_argument(
        "--full-frame",
        action="store_true",
        help="Do not crop the right RGB half of a side-by-side UR-Fall video.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run(
        args.input,
        args.output_dir,
        args.max_frames,
        crop_right_half=False if args.full_frame else None,
    )
    print(f"input: {result['input']}")
    print(f"annotated_video: {result['annotated_video']}")
    print(f"preview_image: {result['preview_image']}")
    print(f"landmark_csv: {result['landmark_csv']}")
    print(f"fps: {result['fps']}")
    print(f"processed_frames: {result['processed_frames']}")
    print(f"detected_frames: {result['detected_frames']}")
    print(f"valid_pose_ratio: {result['valid_pose_ratio']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
