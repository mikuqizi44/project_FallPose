"""Standalone application entry plus non-interactive self-tests.

Modes (all usable from the frozen EXE):
  (default)              launch the PyQt interface
  --self-test <path>     load model + one inference probe, write JSON result
  --source <video>       with --self-test: also replay a video headlessly
  --ui-test <path>       open the real window on a video, capture result + PNG
  --stop-after-ms <n>    stop the ui-test source early
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _startup_error(error: str) -> None:
    """Persist a crash report to a writable, per-user location."""
    try:
        from runtime_paths import user_data_root
        root = user_data_root()
    except Exception:
        root = Path.home() / "FallPose"
    root.mkdir(parents=True, exist_ok=True)
    (root / "startup_error.log").write_text(error, encoding="utf-8")


def self_test(result_path: Path, video_path: str | None = None) -> int:
    import cv2
    import numpy as np
    from app.realtime_app import RealtimeEngine
    from runtime_paths import resource_root, resolve_checkpoint, user_data_root

    engine = RealtimeEngine()
    try:
        window = np.linspace(-0.25, 0.75, 32 * 150, dtype=np.float32).reshape(32, 150)
        checkpoint = resolve_checkpoint(str(engine.runtime.selection["checkpoint"]))
        result = {
            "frozen": bool(getattr(sys, "frozen", False)),
            "python": sys.version.split()[0],
            "resource_root": str(resource_root()),
            "user_data_root": str(user_data_root()),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "probe_probability": float(engine.runtime.predict(window)[0]),
            "model_run": engine.runtime.selection["run_name"],
            "model_name": engine.runtime.selection["model_name"],
            "input_shape": list(engine.runtime.input_shape),
            "probability_threshold": engine.alarm["probability_threshold"],
            "consecutive_windows": engine.alarm["consecutive_windows"],
            "mediapipe_initialized": True,
        }
        if video_path:
            capture = cv2.VideoCapture(video_path)
            if not capture.isOpened():
                raise RuntimeError("Cannot open self-test video: " + video_path)
            fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            crop = "UR-Fall" in video_path and width == 640
            frame_index, next_sample = 0, 0.0
            alarms, predictions = 0, []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    timestamp = frame_index / fps
                    if timestamp + 1e-9 >= next_sample:
                        while next_sample <= timestamp + 1e-9:
                            next_sample += 1.0 / 15.0
                        if crop:
                            frame = frame[:, width // 2:]
                        _, triggered = engine.process(frame)
                        alarms += int(triggered)
                        predictions.append(engine.latest_probability)
                    frame_index += 1
            finally:
                capture.release()
            result.update(sampled_frames=len(predictions), alarms=alarms,
                          probabilities=predictions)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    finally:
        engine.close()
    return 0


def ui_test(result_path: Path, source: str, stop_after_ms: int | None) -> int:
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtCore import QTimer
    from PyQt5.QtGui import QFontDatabase
    from app.realtime_app import FallDetectionWindow

    application = QApplication([])
    result_path.parent.mkdir(parents=True, exist_ok=True)
    window = FallDetectionWindow()
    frames, alarms, errors, timed_out = [], [], [], []
    window.show()
    window.start_source(source)

    def record(frame, state, probability, triggered, event_id, screenshot):
        frames.append(state)
        if triggered:
            alarms.append(event_id)
            window.grab().save(str(result_path.with_suffix(".png")))

    def finish():
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps({
            "frames": len(frames), "alarms": len(alarms),
            "event_rows": window.event_table.rowCount(), "errors": errors,
            "timed_out": bool(timed_out),
            "font_families": len(QFontDatabase().families()),
            "start_buttons_enabled": window.open_button.isEnabled()
            and window.camera_button.isEnabled(),
        }, indent=2), encoding="utf-8")
        if not alarms:
            window.grab().save(str(result_path.with_suffix(".png")))
        window.close()
        application.quit()

    def timeout():
        timed_out.append(True)
        window.stop()

    window.worker.frame_ready.connect(record)
    window.worker.finished.connect(finish)
    window.worker.error.disconnect()
    window.worker.error.connect(errors.append)
    QTimer.singleShot(60000, timeout)
    if stop_after_ms:
        QTimer.singleShot(stop_after_ms, window.stop)
    application.exec_()
    return 1 if errors or timed_out or not frames else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--ui-test", type=Path)
    parser.add_argument("--stop-after-ms", type=int)
    args = parser.parse_args()
    if args.self_test:
        return self_test(args.self_test, args.source)
    if args.ui_test:
        if not args.source:
            raise SystemExit("--ui-test requires --source <video>")
        return ui_test(args.ui_test, args.source, args.stop_after_ms)
    from app.realtime_app import main as app_main
    return app_main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        error = traceback.format_exc()
        _startup_error(error)
        if "--self-test" not in sys.argv and "--ui-test" not in sys.argv:
            try:
                from PyQt5.QtWidgets import QApplication, QMessageBox
                app = QApplication.instance() or QApplication([])
                QMessageBox.critical(None, "启动失败", "请查看用户数据目录中的 startup_error.log")
            except Exception:
                pass
        raise
