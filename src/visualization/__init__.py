"""Visualizações para profundidade, erro, robustez e profiling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def colorize_depth(
    depth: np.ndarray,
    cmap: str = "turbo",
    min_depth: float | None = None,
    max_depth: float | None = None,
) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    lower = float(depth[valid].min()) if min_depth is None else min_depth
    upper = float(depth[valid].max()) if max_depth is None else max_depth
    normalized = np.clip((depth - lower) / max(upper - lower, 1e-8), 0.0, 1.0)
    colored = plt.get_cmap(cmap)(normalized)[..., :3]
    colored[~valid] = 0.0
    return (colored * 255).astype(np.uint8)


def save_comparison(
    rgb: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    output_path: str | Path,
    title: str = "",
) -> None:
    """Salva RGB, predição, GT e erro absoluto em uma figura."""
    error = np.abs(prediction - ground_truth)
    error[~np.isfinite(error)] = 0.0
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(np.clip(rgb.transpose(1, 2, 0), 0.0, 1.0))
    axes[0].set_title("RGB")
    axes[1].imshow(prediction, cmap="turbo", vmin=0.1, vmax=10.0)
    axes[1].set_title("Metric prediction")
    axes[2].imshow(ground_truth, cmap="turbo", vmin=0.1, vmax=10.0)
    axes[2].set_title("Ground truth")
    axes[3].imshow(error, cmap="magma", vmin=0.0, vmax=2.0)
    axes[3].set_title("Absolute error (m)")
    for axis in axes:
        axis.axis("off")
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_rgb(rgb: np.ndarray, output_path: str | Path) -> None:
    image = np.clip(rgb.transpose(1, 2, 0), 0.0, 1.0)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def plot_distance_metrics(
    distance_metrics: dict[str, dict[str, float | int]], output_path: str | Path
) -> None:
    names = list(distance_metrics)
    abs_rel = [distance_metrics[name]["abs_rel"] for name in names]
    rmse = [distance_metrics[name]["rmse"] for name in names]
    delta_1 = [distance_metrics[name]["delta_1"] for name in names]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(names, abs_rel, color="#3366cc")
    axes[0].set_title("AbsRel")
    axes[0].set_xlabel("Ground-truth depth range (m)")
    axes[0].set_ylabel("AbsRel")
    axes[1].bar(names, rmse, color="#dc3912")
    axes[1].set_title("RMSE (m)")
    axes[1].set_xlabel("Ground-truth depth range (m)")
    axes[1].set_ylabel("RMSE (m)")
    axes[2].bar(names, delta_1, color="#ff9900")
    axes[2].set_title("$\\delta_1$")
    axes[2].set_xlabel("Ground-truth depth range (m)")
    axes[2].set_ylabel("$\\delta_1$")
    axes[2].set_ylim(0.0, 1.0)
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_robustness(
    results: dict[str, list[dict[str, Any]]], output_path: str | Path
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, rows in results.items():
        severities = [row["severity"] for row in rows]
        axes[0].plot(severities, [row["abs_rel"] for row in rows], marker="o", label=name)
        axes[1].plot(severities, [row["rmse"] for row in rows], marker="o", label=name)
    axes[0].set_title("AbsRel degradation")
    axes[0].set_ylabel("AbsRel")
    axes[1].set_title("RMSE degradation")
    axes[1].set_ylabel("RMSE (m)")
    for axis in axes:
        axis.set_xlabel("Severity (configuration index)")
        axis.grid(alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_profiling(results: list[dict[str, Any]], output_path: str | Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    labels = [row["label"] for row in results]
    axes[0].bar(labels, [row["fps"] for row in results], color="#109618")
    axes[0].set_ylabel("FPS")
    axes[0].set_title("Performance by backend/resolution")
    axes[0].set_xlabel("Backend / resolution")
    axes[1].bar(
        labels, [row["mean_latency_ms"] for row in results], color="#990099"
    )
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_xlabel("Backend / resolution")
    for axis in axes:
        axis.tick_params(axis="x", rotation=40)
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
