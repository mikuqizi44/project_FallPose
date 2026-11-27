"""PyQt5 real-time/replay interface using the frozen BiLSTM alarm pipeline."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
if str(OUTPUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUTPUT_ROOT))

from data_pipeline.build_temporal_windows import build_frame_features
from data_pipeline.mediapipe_runtime import prepare_mediapipe_import

prepare_mediapipe_import()
import mediapipe as mp
import torch
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from inference.alarm_state_machine import AlarmStateMachine, NORMAL
from inference.model_runtime import SequenceModelRuntime
from inference.posture import load_feature_indices, posture_summary
from runtime_paths import resource_root, user_data_root


class RealtimeEngine:
    """Process one frame at a time while sharing offline model logic."""

    def __init__(self) -> None:
        self.temporal = json.loads(
            (resource_root() / "configs" / "temporal_features.json").read_text(
                encoding="utf-8"
            )
        )
        self.pose_config = json.loads(
            (resource_root() / "configs" / "pose_extraction.json").read_text(
                encoding="utf-8"
            )
        )
        self.alarm = json.loads(
            (resource_root() / "deployment" / "alarm_thresholds.json").read_text(
                encoding="utf-8"
            )
        )
        self.runtime = SequenceModelRuntime()
        self.indices = load_feature_indices(resource_root())
        self.pose = self._new_pose()
        self.machine = self._new_machine()
        self.landmark_buffer: List[np.ndarray] = []
        self.detected_buffer: List[bool] = []
        self.sample_count = 0
        self.latest_probability = 0.0
        self.latest_state = NORMAL
        self.latest_event_id: int | None = None
        self.latest_screenshot = ""
        self.session_id = uuid.uuid4().hex[:12]
        self.event_dir = user_data_root() / "events"
        self.event_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.event_dir / "realtime_events.csv"
        if not self.log_path.exists():
            with self.log_path.open("w", encoding="utf-8-sig", newline="") as handle:
                csv.writer(handle).writerow(
                    ["timestamp", "state", "probability", "event_id", "screenshot"]
                )

    def _new_pose(self):
        return mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=int(self.pose_config["model_complexity"]),
            smooth_landmarks=True,
            min_detection_confidence=float(self.pose_config["min_detection_confidence"]),
            min_tracking_confidence=float(self.pose_config["min_tracking_confidence"]),
        )

    def _new_machine(self) -> AlarmStateMachine:
        return AlarmStateMachine(
            float(self.alarm["probability_threshold"]),
            int(self.alarm["consecutive_windows"]),
            float(self.alarm["recovery_threshold"]),
            int(self.alarm["recovery_windows"]),
        )

    def reset(self) -> None:
        self.pose.close()
        self.pose = self._new_pose()
        self.machine.reset()
        self.landmark_buffer.clear()
        self.detected_buffer.clear()
        self.sample_count = 0
        self.latest_probability = 0.0
        self.latest_state = NORMAL
        self.latest_event_id = None
        self.latest_screenshot = ""
        self.session_id = uuid.uuid4().hex[:12]

    def close(self) -> None:
        self.pose.close()

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, bool]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.pose.process(rgb)
        values = np.full((33, 4), np.nan, dtype=np.float32)
        detected = result.pose_landmarks is not None
        if detected:
            for index, point in enumerate(result.pose_landmarks.landmark):
                values[index] = (point.x, point.y, point.z, point.visibility)
        self.landmark_buffer.append(values)
        self.detected_buffer.append(detected)
        window_size = int(self.temporal["window_size"])
        stride = int(self.temporal["window_stride"])
        alarm_triggered = False

        if len(self.landmark_buffer) > window_size:
            self.landmark_buffer.pop(0)
            self.detected_buffer.pop(0)
        if (
            len(self.landmark_buffer) == window_size
            and (self.sample_count + 1 - window_size) % stride == 0
        ):
            raw = np.stack(self.landmark_buffer)
            features, usable = build_frame_features(
                raw,
                np.asarray(self.detected_buffer),
                float(self.temporal["target_fps"]),
                int(self.temporal["max_interpolation_gap"]),
                float(self.temporal["visibility_threshold"]),
            )
            valid_ratio = float(np.mean(usable))
            torso, hip_y = posture_summary(features, self.indices)
            posture_ok = (
                valid_ratio >= float(self.temporal["min_window_pose_ratio"])
                and torso >= float(self.alarm["torso_inclination_threshold"])
                and hip_y >= float(self.alarm["hip_y_threshold"])
            )
            self.latest_probability = (
                float(self.runtime.predict(features)[0])
                if valid_ratio >= float(self.temporal["min_window_pose_ratio"])
                else 0.0
            )
            decision = self.machine.update(self.latest_probability, posture_ok)
            self.latest_state = decision.state
            self.latest_event_id = decision.event_id
            alarm_triggered = decision.alarm_triggered
            if alarm_triggered:
                screenshot = self.event_dir / f"event_{self.session_id}_{decision.event_id}.jpg"
                encoded_ok, encoded = cv2.imencode(".jpg", frame)
                if not encoded_ok:
                    raise RuntimeError("Cannot encode alarm screenshot")
                screenshot.write_bytes(encoded.tobytes())
                self.latest_screenshot = str(screenshot)
                with self.log_path.open("a", encoding="utf-8-sig", newline="") as handle:
                    csv.writer(handle).writerow(
                        [
                            time.strftime("%Y-%m-%d %H:%M:%S"),
                            decision.state,
                            round(self.latest_probability, 6),
                            decision.event_id,
                            str(screenshot),
                        ]
                    )
        self.sample_count += 1
        annotated = frame.copy()
        if result.pose_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                annotated, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS
            )
        color = (0, 0, 255) if self.latest_state == "CONFIRMED" else (0, 180, 0)
        overlay = f"state={self.latest_state} p_fall={self.latest_probability:.2f}"
        text_width = cv2.getTextSize(overlay, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
        font_scale = min(0.7, 0.7 * max(1, frame.shape[1] - 24) / max(1, text_width))
        cv2.putText(
            annotated,
            overlay,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            2,
            cv2.LINE_AA,
        )
        return annotated, alarm_triggered


class VideoWorker(QThread):
    frame_ready = pyqtSignal(object, str, float, bool, str, str)
    error = pyqtSignal(str)
    ready = pyqtSignal()

    def __init__(self, source: str | int, crop_mode: str = "auto") -> None:
        super().__init__()
        self.source = source
        self.crop_mode = crop_mode

    def run(self) -> None:
        capture = None
        engine = None
        try:
            engine = RealtimeEngine()
            capture = cv2.VideoCapture(self.source)
            if not capture.isOpened():
                raise RuntimeError("Cannot open video source")
            self.ready.emit()
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            fps = fps if np.isfinite(fps) and fps > 0 else 30.0
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            crop_right = self.crop_mode == "ur-rgb" or (
                self.crop_mode == "auto" and isinstance(self.source, str)
                and "UR-Fall" in self.source and width == 640
            )
            target_fps = float(engine.temporal["target_fps"])
            next_sample_time = 0.0
            frame_index = 0
            started = time.perf_counter()
            is_file = isinstance(self.source, str) and Path(self.source).is_file()
            while not self.isInterruptionRequested():
                ok, frame = capture.read()
                if not ok:
                    break
                timestamp = frame_index / fps if is_file else time.perf_counter() - started
                if crop_right:
                    frame = frame[:, width // 2 :]
                if timestamp + 1e-9 >= next_sample_time:
                    while next_sample_time <= timestamp + 1e-9:
                        next_sample_time += 1.0 / target_fps
                    annotated, triggered = engine.process(frame)
                    self.frame_ready.emit(
                        annotated, engine.latest_state, engine.latest_probability,
                        triggered, str(engine.latest_event_id or ""), engine.latest_screenshot,
                    )
                frame_index += 1
                if is_file:
                    deadline = frame_index / fps
                    while not self.isInterruptionRequested():
                        remaining = deadline - (time.perf_counter() - started)
                        if remaining <= 0:
                            break
                        self.msleep(max(1, min(20, int(remaining * 1000))))
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            if capture is not None:
                capture.release()
            if engine is not None:
                engine.close()


class ProbabilityBar(QFrame):
    """Horizontal fall-probability bar with a marker at the alarm threshold."""

    def __init__(self, threshold: float) -> None:
        super().__init__()
        self.threshold = float(threshold)
        self.value = 0.0
        self.setMinimumHeight(14)
        self.setMaximumHeight(14)
        self.setStyleSheet("background: transparent;")

    def set_value(self, value: float) -> None:
        self.value = max(0.0, min(1.0, float(value)))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width, height = self.width(), self.height()
        radius = height / 2
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor("#E9ECEF"))
        painter.drawRoundedRect(0, 0, width, height, radius, radius)
        fill_width = int(width * self.value)
        if fill_width > 0:
            color = QColor("#C0392B") if self.value >= self.threshold else QColor("#1D9E75")
            painter.setBrush(color)
            painter.drawRoundedRect(0, 0, fill_width, height, radius, radius)
        marker_x = int(width * self.threshold)
        painter.setPen(QPen(QColor("#2C3E50"), 2))
        painter.drawLine(marker_x, 0, marker_x, height)
        painter.end()


class FallDetectionWindow(QMainWindow):
    STATE_STYLE = {
        "NORMAL": ("NORMAL 正常", "#0F6E56", "#E1F5EE"),
        "SUSPECTED": ("SUSPECTED 疑似", "#854F0B", "#FAEEDA"),
        "CONFIRMED": ("CONFIRMED 跌倒", "#A32D2D", "#FCEBEB"),
        "RECOVERY": ("RECOVERY 恢复中", "#185FA5", "#E6F1FB"),
    }

    def __init__(self, source: str | None = None) -> None:
        super().__init__()
        self.setWindowTitle("老人跌倒检测系统")
        self.resize(1200, 860)
        self.setStyleSheet("QMainWindow { background: #F5F6F8; }")
        self.worker: VideoWorker | None = None
        self.source = source
        self.frame_counter = 0
        self.sample_every = 1
        self.crop_right = False
        self.log_expanded = True
        alarm = json.loads(
            (resource_root() / "deployment" / "alarm_thresholds.json").read_text(encoding="utf-8")
        )
        self.alarm_threshold = float(alarm["probability_threshold"])

        title = QLabel("老人跌倒检测系统")
        title.setStyleSheet(
            "font-size: 20px; font-weight: 600; color: #1F2D3D; padding: 2px 0 6px 0;"
        )

        self.video_label = QLabel("请选择视频或启动摄像头")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 380)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setStyleSheet(
            "background: #10151C; color: #8A97A6; font-size: 15px; "
            "border: 1px solid #2C3440; border-radius: 10px;"
        )

        button_bar = QHBoxLayout()
        button_bar.setSpacing(12)
        self.open_button = QPushButton("打开视频")
        self.camera_button = QPushButton("摄像头")
        self.stop_button = QPushButton("停止")
        self.open_button.setObjectName("openButton")
        self.camera_button.setObjectName("cameraButton")
        self.stop_button.setObjectName("stopButton")
        for button in (self.open_button, self.camera_button, self.stop_button):
            button.setMinimumHeight(48)
            button.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(self.styleSheet() + """
            QPushButton#openButton { background: #185FA5; color: white; border: none;
                border-radius: 8px; font-size: 15px; font-weight: 600; }
            QPushButton#openButton:hover { background: #0C447C; }
            QPushButton#cameraButton { background: #0F6E56; color: white; border: none;
                border-radius: 8px; font-size: 15px; font-weight: 600; }
            QPushButton#cameraButton:hover { background: #085041; }
            QPushButton#stopButton { background: #A32D2D; color: white; border: none;
                border-radius: 8px; font-size: 15px; font-weight: 600; }
            QPushButton#stopButton:hover { background: #791F1F; }
            QPushButton:disabled { background: #B9C0C8 !important; color: #F0F2F5 !important; }
        """)
        self.open_button.clicked.connect(self.open_video)
        self.camera_button.clicked.connect(self.open_camera)
        self.stop_button.clicked.connect(self.stop)
        button_bar.addWidget(self.open_button)
        button_bar.addWidget(self.camera_button)
        button_bar.addWidget(self.stop_button)

        self.status_badge = QLabel("NORMAL 正常")
        self.status_badge.setStyleSheet(
            "font-size: 16px; font-weight: 600; color: #0F6E56; "
            "background: #E1F5EE; border-radius: 8px; padding: 5px 14px;"
        )
        self.source_label = QLabel("视频源：未选择")
        self.source_label.setStyleSheet("font-size: 13px; color: #5F6B7A;")
        self.probability_value = QLabel("0.00")
        self.probability_value.setStyleSheet(
            "font-size: 32px; font-weight: 600; color: #1F2D3D; min-width: 72px;"
        )
        self.probability_bar = ProbabilityBar(self.alarm_threshold)
        prob_caption = QLabel("跌倒概率 p_fall")
        prob_caption.setStyleSheet("font-size: 12px; color: #5F6B7A;")
        threshold_caption = QLabel(f"报警阈值 {self.alarm_threshold:.2f}")
        threshold_caption.setStyleSheet("font-size: 12px; color: #5F6B7A;")
        captions = QHBoxLayout()
        captions.addWidget(prob_caption)
        captions.addStretch(1)
        captions.addWidget(threshold_caption)

        status_layout = QVBoxLayout()
        status_layout.setSpacing(8)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status_badge)
        status_row.addWidget(self.source_label)
        status_row.addStretch(1)
        status_row.addWidget(self.probability_value)
        status_layout.addLayout(status_row)
        status_layout.addWidget(self.probability_bar)
        status_layout.addLayout(captions)
        status_card = QFrame()
        status_card.setStyleSheet(
            "QFrame { background: white; border: 1px solid #E4E8ED; "
            "border-radius: 10px; padding: 12px 16px; }"
        )
        status_card.setLayout(status_layout)

        self.log_toggle = QPushButton("▾  事件日志  （点击折叠 / 展开）")
        self.log_toggle.setCheckable(True)
        self.log_toggle.setChecked(True)
        self.log_toggle.setStyleSheet(
            "QPushButton { background: #EAEFF5; color: #1F2D3D; border: none; "
            "border-radius: 8px; text-align: left; padding: 8px 12px; "
            "font-size: 14px; font-weight: 600; }"
            "QPushButton:hover { background: #DDE5EE; }"
        )
        self.log_toggle.toggled.connect(self.on_log_toggled)
        self.event_table = QTableWidget(0, 4)
        self.event_table.setHorizontalHeaderLabels(["时间", "事件ID", "跌倒概率", "截图"])
        self.event_table.horizontalHeader().setStretchLastSection(True)
        self.event_table.verticalHeader().setVisible(False)
        self.event_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.event_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.event_table.setMaximumHeight(110)
        self.event_table.setStyleSheet(
            "QTableWidget { background: white; border: 1px solid #E4E8ED; "
            "border-radius: 8px; font-size: 12px; gridline-color: #EEF1F5; }"
            "QHeaderView::section { background: #F4F6F9; color: #3A4756; "
            "font-size: 12px; font-weight: 600; padding: 5px; border: none; }"
        )
        log_layout = QVBoxLayout()
        log_layout.setSpacing(6)
        log_layout.addWidget(self.log_toggle)
        log_layout.addWidget(self.event_table)
        log_card = QFrame()
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_card.setLayout(log_layout)

        layout = QVBoxLayout()
        layout.setContentsMargins(18, 14, 18, 16)
        layout.setSpacing(12)
        layout.addWidget(title)
        layout.addWidget(self.video_label, 1)
        layout.addLayout(button_bar)
        layout.addWidget(status_card)
        layout.addWidget(log_card)
        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        if source:
            self.start_source(source)

    def on_log_toggled(self, checked: bool) -> None:
        self.log_expanded = checked
        self.event_table.setVisible(checked)
        self.log_toggle.setText(
            "▾  事件日志  （点击折叠 / 展开）" if checked else "▸  事件日志  （点击展开）"
        )

    def start_source(self, source: str | int) -> None:
        if self.worker is not None and self.worker.isRunning():
            QMessageBox.information(self, "视频源运行中", "请先停止当前视频源。")
            return
        self.source_label.setText(f"视频源：{source}")
        self.worker = VideoWorker(source)
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.error.connect(lambda message: QMessageBox.critical(self, "检测错误", message))
        self.worker.finished.connect(self.source_finished)
        self.open_button.setEnabled(False)
        self.camera_button.setEnabled(False)
        self.set_status("NORMAL", "加载模型中…", 0.0)
        self.worker.start()

    def source_finished(self) -> None:
        self.open_button.setEnabled(True)
        self.camera_button.setEnabled(True)

    def open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", str(PROJECT_ROOT), "Video (*.mp4 *.avi *.mov)")
        if path:
            self.start_source(path)

    def open_camera(self) -> None:
        self.start_source(0)

    def set_status(self, state: str, text: str | None = None, probability: float = 0.0) -> None:
        label, color, background = self.STATE_STYLE.get(
            state, (state, "#185FA5", "#E6F1FB")
        )
        if text is not None:
            label = text
        self.status_badge.setText(label)
        self.status_badge.setStyleSheet(
            f"font-size: 16px; font-weight: 600; color: {color}; "
            f"background: {background}; border-radius: 8px; padding: 5px 14px;"
        )
        self.probability_value.setText(f"{probability:.2f}")
        self.probability_bar.set_value(probability)

    def show_frame(self, annotated, state, probability, alarm_triggered, event_id, screenshot) -> None:
        self.set_status(state, probability=probability)
        if state == "CONFIRMED" and alarm_triggered:
            QApplication.beep()
            row = self.event_table.rowCount()
            self.event_table.insertRow(row)
            values = [
                time.strftime("%H:%M:%S"),
                event_id,
                f"{probability:.3f}",
                screenshot,
            ]
            for column, value in enumerate(values):
                self.event_table.setItem(row, column, QTableWidgetItem(value))
            if not self.log_expanded:
                self.log_toggle.setChecked(True)
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(image.copy()).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def stop(self) -> None:
        if self.worker is not None:
            self.worker.requestInterruption()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop()
        if self.worker is not None and self.worker.isRunning():
            event.ignore()
            self.worker.finished.connect(self.close)
            return
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=None, help="Optional MP4 path; omit for the file chooser.")
    args = parser.parse_args()
    app = QApplication(sys.argv)
    window = FallDetectionWindow(args.source)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
