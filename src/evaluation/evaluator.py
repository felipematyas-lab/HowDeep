"""Avaliação de profundidade com métricas globais e faixas de distância."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import torch

from .calibration import MetricCalibrator
from .metrics import MetricsAccumulator, compute_depth_metrics

LOGGER = logging.getLogger("depth_estimation")


@dataclass
class EvaluationResult:
    metrics: dict[str, float | int]
    distance_metrics: dict[str, dict[str, float | int]]
    per_sample: list[dict[str, Any]]
    latency_ms: dict[str, float]
    num_samples: int
    total_time_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "metrics": self.metrics,
            "distance_metrics": self.distance_metrics,
            "per_sample": self.per_sample,
            "latency_ms": self.latency_ms,
            "num_samples": self.num_samples,
            "total_time_seconds": self.total_time_seconds,
        }


class DepthEvaluator:
    """Executa inferência e avalia predições métricas contra o ground truth."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        calibrator: MetricCalibrator | None = None,
        min_depth: float = 0.1,
        max_depth: float = 10.0,
        distance_bins: Iterable[tuple[float, float]] | None = None,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.calibrator = calibrator
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.distance_bins = list(distance_bins or [])

    def _predict(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            relative = self.model(images)
        if self.calibrator is None:
            return relative
        return self.calibrator.transform_tensor(relative)

    def evaluate_dataloader(
        self,
        dataloader: Any,
        verbose: bool = True,
        image_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> EvaluationResult:
        overall = MetricsAccumulator(self.min_depth, self.max_depth)
        distance_accumulators = {
            f"[{lower:g},{upper:g}) m": MetricsAccumulator(
                self.min_depth, self.max_depth
            )
            for lower, upper in self.distance_bins
        }
        per_sample: list[dict[str, Any]] = []
        latencies: list[float] = []
        total_start = time.perf_counter()

        for batch_index, batch in enumerate(dataloader):
            images = batch["image"].to(self.device, non_blocking=True)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            prediction = self._predict(images)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            predictions = prediction.squeeze(1).cpu().numpy()
            ground_truth = batch["depth"].squeeze(1).cpu().numpy()
            indices = batch.get("index", torch.arange(len(predictions))).tolist()
            for sample_index, (pred, gt, source_index) in enumerate(
                zip(predictions, ground_truth, indices)
            ):
                overall.update(pred, gt)
                sample_metrics = compute_depth_metrics(
                    pred, gt, self.min_depth, self.max_depth
                )
                for (lower, upper), accumulator in zip(
                    self.distance_bins, distance_accumulators.values()
                ):
                    selected = (gt >= lower) & (gt < upper)
                    accumulator.update(pred[selected], gt[selected])
                per_sample.append(
                    {
                        "sample_index": len(per_sample),
                        "source_index": int(source_index),
                        "latency_ms": elapsed_ms / len(predictions),
                        **sample_metrics.to_dict(),
                    }
                )
                if image_callback is not None:
                    image_callback(
                        {
                            "image": batch["image"][sample_index].numpy(),
                            "prediction": pred,
                            "ground_truth": gt,
                            "source_index": int(source_index),
                            "sample_index": len(per_sample) - 1,
                        }
                    )
            latencies.append(elapsed_ms / len(predictions))
            if verbose:
                LOGGER.info("Lote %d concluído", batch_index + 1)

        total_time = time.perf_counter() - total_start
        latency_array = np.asarray(latencies or [0.0])
        return EvaluationResult(
            metrics=overall.compute().to_dict(),
            distance_metrics={
                name: accumulator.compute().to_dict()
                for name, accumulator in distance_accumulators.items()
            },
            per_sample=per_sample,
            latency_ms={
                "mean": float(np.mean(latency_array)),
                "median": float(np.median(latency_array)),
                "p95": float(np.percentile(latency_array, 95)),
                "min": float(np.min(latency_array)),
                "max": float(np.max(latency_array)),
            },
            num_samples=len(per_sample),
            total_time_seconds=total_time,
        )
