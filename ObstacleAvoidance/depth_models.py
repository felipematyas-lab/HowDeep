"""Modelos de profundidade com uma interface única: RGB uint8 -> profundidade (m).

Modelos:
  midas            MiDaS v2.1 Small      (PyTorch, projeto DepthEstimation)
  depth_anything   Depth Anything V2 Small (PyTorch, projeto DepthEstimation)

MiDaS e Depth Anything dão profundidade *relativa*; eles precisam de um calibrador
afim (arquivo calibrators/<modelo>.json, gerado por calibrate.py com o NYU).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MIN_DEPTH, MAX_DEPTH = 0.1, 10.0

TORCH_NAMES = {
    "midas": "midas_v21_small_256",
    "depth_anything": "depth_anything_v2_small",
}


class TorchRelative:
    """MiDaS / Depth Anything via os wrappers do projeto DepthEstimation + calibrador."""

    def __init__(self, key: str, depth_project: str | Path, calibrator: str | Path | None = None):
        import torch
        project = Path(depth_project).resolve()
        if not (project / "src" / "models").is_dir():
            raise FileNotFoundError(f"Projeto DepthEstimation não encontrado em {project} "
                                    "(use --depth-project).")
        sys.path.insert(0, str(project))
        from src.models import create_model, resolve_model_config
        from src.utils import load_config

        self.name = key
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = load_config(project / "configs" / "config.yaml")
        mc = resolve_model_config(cfg, TORCH_NAMES[key])
        mc["device"] = self.device
        self.model = create_model({"model": mc})

        calibrator = Path(calibrator) if calibrator else HERE / "calibrators" / f"{key}.json"
        if not calibrator.is_file():
            raise FileNotFoundError(
                f"Calibrador {calibrator} não existe. Gere com:\n"
                f"  python calibrate.py --model {key} --depth-project {project}")
        c = json.loads(calibrator.read_text())
        self.scale, self.shift = float(c["scale"]), float(c["shift"])

    def predict_relative(self, rgb: np.ndarray) -> np.ndarray:
        """Saída bruta do modelo (inverso da profundidade, escala arbitrária), float64 HxW."""
        t = self.torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
        with self.torch.no_grad():
            return self.model(t.to(self.device))[0].cpu().numpy().astype(np.float64)

    def to_depth(self, rel: np.ndarray) -> np.ndarray:
        """Aplica o calibrador afim (em inverso da profundidade) e devolve metros."""
        inv = np.maximum(self.scale * rel + self.shift, 1.0 / MAX_DEPTH)  # 1/profundidade
        return np.clip(1.0 / inv, MIN_DEPTH, MAX_DEPTH).astype(np.float32)

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        return self.to_depth(self.predict_relative(rgb))


def load_model(name: str, depth_project: str | Path = HERE.parent / "DepthEstimation",
               calibrator: str | Path | None = None):
    if name in TORCH_NAMES:
        return TorchRelative(name, depth_project, calibrator)
    raise ValueError(f"Modelo desconhecido: {name}. Use midas ou depth_anything.")
