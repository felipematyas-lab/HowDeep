"""Métricas padrão de profundidade monocular e agregação por pixels."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


@dataclass
class DepthMetrics:
    abs_rel: float = 0.0
    sq_rel: float = 0.0
    rmse: float = 0.0
    rmse_log: float = 0.0
    delta_1: float = 0.0
    delta_2: float = 0.0
    delta_3: float = 0.0
    pixel_count: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def _valid_mask(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    min_depth: float,
    max_depth: float,
) -> np.ndarray:
    return (
        np.isfinite(prediction)
        & np.isfinite(ground_truth)
        & (prediction >= min_depth)
        & (prediction <= max_depth)
        & (ground_truth >= min_depth)
        & (ground_truth <= max_depth)
    )


class MetricsAccumulator:
    """Acumula estatísticas para RMSE global correto (não média de RMSEs)."""

    def __init__(self, min_depth: float = 0.1, max_depth: float = 10.0) -> None:
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.abs_rel_sum = 0.0
        self.sq_rel_sum = 0.0
        self.squared_error_sum = 0.0
        self.log_squared_error_sum = 0.0
        self.delta_counts = np.zeros(3, dtype=np.int64)

    def update(
        self, prediction: np.ndarray, ground_truth: np.ndarray
    ) -> DepthMetrics:
        prediction = np.asarray(prediction, dtype=np.float64).ravel()
        ground_truth = np.asarray(ground_truth, dtype=np.float64).ravel()
        valid = _valid_mask(
            prediction, ground_truth, self.min_depth, self.max_depth
        )
        if not np.any(valid):
            return self.compute()
        pred = prediction[valid]
        gt = ground_truth[valid]
        difference = pred - gt
        ratio = np.maximum(pred / gt, gt / pred)
        self.count += gt.size
        self.abs_rel_sum += float(np.sum(np.abs(difference) / gt))
        self.sq_rel_sum += float(np.sum(np.square(difference) / gt))
        self.squared_error_sum += float(np.sum(np.square(difference)))
        self.log_squared_error_sum += float(
            np.sum(np.square(np.log(pred) - np.log(gt)))
        )
        self.delta_counts += np.array(
            [
                np.count_nonzero(ratio < 1.25),
                np.count_nonzero(ratio < 1.25**2),
                np.count_nonzero(ratio < 1.25**3),
            ]
        )
        return self.compute()

    def compute(self) -> DepthMetrics:
        if self.count == 0:
            return DepthMetrics()
        return DepthMetrics(
            abs_rel=self.abs_rel_sum / self.count,
            sq_rel=self.sq_rel_sum / self.count,
            rmse=float(np.sqrt(self.squared_error_sum / self.count)),
            rmse_log=float(np.sqrt(self.log_squared_error_sum / self.count)),
            delta_1=float(self.delta_counts[0] / self.count),
            delta_2=float(self.delta_counts[1] / self.count),
            delta_3=float(self.delta_counts[2] / self.count),
            pixel_count=self.count,
        )


def compute_depth_metrics(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
) -> DepthMetrics:
    """Calcula métricas de uma imagem ou de um conjunto achatado de pixels."""
    accumulator = MetricsAccumulator(min_depth, max_depth)
    return accumulator.update(prediction, ground_truth)


def compute_metrics_per_distance_bin(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    distance_bins: Iterable[tuple[float, float]],
    min_depth: float = 0.1,
    max_depth: float = 10.0,
) -> dict[str, DepthMetrics]:
    """Calcula métricas usando a profundidade GT para definir cada faixa."""
    prediction = np.asarray(prediction, dtype=np.float64).ravel()
    ground_truth = np.asarray(ground_truth, dtype=np.float64).ravel()
    valid = _valid_mask(
        prediction, ground_truth, min_depth, max_depth
    )
    pred = prediction[valid]
    gt = ground_truth[valid]
    results: dict[str, DepthMetrics] = {}
    for lower, upper in distance_bins:
        selected = (gt >= lower) & (gt < upper)
        accumulator = MetricsAccumulator(min_depth, max_depth)
        accumulator.update(pred[selected], gt[selected])
        results[f"[{lower:g},{upper:g}) m"] = accumulator.compute()
    return results
