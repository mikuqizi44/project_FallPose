"""Load the frozen sequence model and apply train-only normalization."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = PROJECT_ROOT / "output"
if str(OUTPUT_ROOT) not in sys.path:
    sys.path.insert(0, str(OUTPUT_ROOT))

from models import create_sequence_model
from runtime_paths import resource_root, resolve_checkpoint
from training.training_utils import standardize


class SequenceModelRuntime:
    """Inference-only wrapper around the selected frozen checkpoint."""

    def __init__(self, selection_path: Path | None = None) -> None:
        if selection_path is None:
            selection_path = resource_root() / "deployment" / "selected_model.json"
        self.selection: Dict[str, object] = json.loads(
            selection_path.read_text(encoding="utf-8")
        )
        checkpoint_path = resolve_checkpoint(str(self.selection["checkpoint"]))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.config = checkpoint["config"]
        self.mean = checkpoint["mean"]
        self.std = checkpoint["std"]
        self.model = create_sequence_model(self.config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.input_shape: Tuple[int, int] = tuple(self.selection["input_shape"])  # type: ignore[arg-type]

    def predict(self, windows: np.ndarray) -> np.ndarray:
        if windows.ndim == 2:
            windows = windows[None, ...]
        if tuple(windows.shape[1:]) != self.input_shape:
            raise ValueError(
                f"Expected windows [N, {self.input_shape[0]}, {self.input_shape[1]}], "
                f"received {windows.shape}"
            )
        normalized = standardize(windows.astype(np.float32), self.mean, self.std)
        tensor = torch.from_numpy(normalized).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            return torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
