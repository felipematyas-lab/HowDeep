"""Calibração métrica da profundidade relativa do Depth Anything V2."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


@dataclass(frozen=True)
class MetricCalibrator:
    """Ajuste global ``1/depth = scale * relative + shift``."""

    scale: float
    shift: float
    min_depth: float = 0.1
    max_depth: float = 10.0
    fit_samples: int = 0
    fit_pixels: int = 0

    def transform(self, relative: np.ndarray) -> np.ndarray:
        """Converte profundidade relativa em profundidade métrica estimada."""
        values = np.asarray(relative, dtype=np.float64)
        inverse = self.scale * values + self.shift
        valid_inverse = np.isfinite(inverse) & (inverse > 1.0 / self.max_depth)
        depth = np.full(values.shape, np.nan, dtype=np.float32)
        depth[valid_inverse] = (1.0 / inverse[valid_inverse]).astype(np.float32)
        return np.clip(depth, self.min_depth, self.max_depth)

    def transform_tensor(self, relative: torch.Tensor) -> torch.Tensor:
        inverse = self.scale * relative + self.shift
        depth = torch.where(
            torch.isfinite(inverse) & (inverse > 1.0 / self.max_depth),
            1.0 / inverse.clamp_min(1e-8),
            torch.full_like(inverse, torch.nan),
        )
        return depth.clamp(self.min_depth, self.max_depth)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: str | Path) -> "MetricCalibrator":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def fit_metric_calibrator(
    model: torch.nn.Module,
    dataloader: Any,
    device: torch.device,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
    max_samples: int = 200,
    max_fit_pixels: int | None = 100_000,
    seed: int = 42,
) -> MetricCalibrator:
    """Ajusta escala/deslocamento somente nas amostras fornecidas.

    Somas suficientes ``X'X`` e ``X'Y`` são acumuladas em streaming, evitando
    manter dezenas de milhões de pixels em RAM. ``max_fit_pixels`` opcional
    limita o número de pixels considerados por amostra.
    """
    model.eval()
    generator = np.random.default_rng(seed)
    normal_equations = np.zeros((2, 2), dtype=np.float64)
    target_vector = np.zeros(2, dtype=np.float64)
    target_square_sum = 0.0
    samples = 0
    fit_pixels = 0

    with torch.no_grad():
        for batch in dataloader:
            images = batch["image"].to(device)
            gt = batch["depth"].squeeze(1).cpu().numpy()
            relative = model(images).cpu().numpy()
            for prediction, ground_truth in zip(relative, gt):
                valid = (
                    np.isfinite(prediction)
                    & np.isfinite(ground_truth)
                    & (ground_truth >= min_depth)
                    & (ground_truth <= max_depth)
                    & (prediction > 0)
                )
                if not np.any(valid):
                    continue
                x_values = prediction[valid].astype(np.float64)
                y_values = (1.0 / ground_truth[valid]).astype(np.float64)
                if max_fit_pixels and x_values.size > max_fit_pixels:
                    selected = generator.choice(x_values.size, max_fit_pixels, replace=False)
                    x_values = x_values[selected]
                    y_values = y_values[selected]
                design = np.column_stack([x_values, np.ones_like(x_values)])
                normal_equations += design.T @ design
                target_vector += design.T @ y_values
                target_square_sum += float(np.sum(np.square(y_values)))
                fit_pixels += int(x_values.size)
                samples += 1
                if samples >= max_samples:
                    break
            if samples >= max_samples:
                break

    if fit_pixels == 0:
        raise RuntimeError("Nenhum pixel válido para calibrar o modelo.")
    scale, shift = np.linalg.lstsq(normal_equations, target_vector, rcond=None)[0]
    if scale <= 0:
        raise RuntimeError(
            f"Calibração produziu escala inválida ({scale:.6g}); revise os dados."
        )
    coefficients = np.array([scale, shift], dtype=np.float64)
    residual_sum = (
        target_square_sum
        - 2.0 * float(coefficients @ target_vector)
        + float(coefficients @ normal_equations @ coefficients)
    )
    residual_rmse = float(np.sqrt(max(0.0, residual_sum) / fit_pixels))
    LOGGER.info(
        "Calibrador: scale=%.6g shift=%.6g pixels=%d rmse_inverso=%.6f",
        scale,
        shift,
        fit_pixels,
        residual_rmse,
    )
    return MetricCalibrator(
        scale=float(scale),
        shift=float(shift),
        min_depth=min_depth,
        max_depth=max_depth,
        fit_samples=samples,
        fit_pixels=fit_pixels,
    )


LOGGER = __import__("logging").getLogger("depth_estimation")
