"""Avaliação métrica, calibração e métricas de profundidade."""

from .calibration import MetricCalibrator, fit_metric_calibrator
from .evaluator import DepthEvaluator, EvaluationResult
from .metrics import (
    DepthMetrics,
    MetricsAccumulator,
    compute_depth_metrics,
    compute_metrics_per_distance_bin,
)

__all__ = [
    "DepthMetrics",
    "DepthEvaluator",
    "EvaluationResult",
    "MetricCalibrator",
    "MetricsAccumulator",
    "compute_depth_metrics",
    "compute_metrics_per_distance_bin",
    "fit_metric_calibrator",
]
