"""Validate the frozen EXE self-test result against the source release spec."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit("usage: verify_frozen.py <self_test.json>")
    result = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    manifest = json.loads(
        (ROOT / "releases" / "FallPose" / "release_manifest.json").read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "deployment" / "selected_model.json").read_text(encoding="utf-8"))

    checks = {
        "frozen": result.get("frozen") is True,
        "model_run": result.get("model_run") == "main_attention" == manifest["deployed_run"],
        "model_name": result.get("model_name") == "BiLSTM-Attention",
        "checkpoint_hash": result.get("checkpoint_sha256")
        == manifest["resources_sha256"]["experiments/main_attention/best_attention_v2.pt"],
        "input_shape": result.get("input_shape") == [32, 150] == selection["input_shape"],
        "threshold": abs(result.get("probability_threshold", -1) - 0.45) < 1e-9,
        "consecutive_windows": result.get("consecutive_windows") == 2,
        "probe_finite": isinstance(result.get("probe_probability"), float)
        and 0.0 <= result["probe_probability"] <= 1.0,
        "mediapipe": result.get("mediapipe_initialized") is True,
    }
    print(json.dumps({
        "passed": all(checks.values()),
        "checks": checks,
        "probe_probability": result.get("probe_probability"),
        "resource_root": result.get("resource_root"),
        "user_data_root": result.get("user_data_root"),
    }, indent=2, ensure_ascii=False))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
