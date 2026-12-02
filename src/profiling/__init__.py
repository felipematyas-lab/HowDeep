"""Profiling de FPS, latência, memória e formatos de exportação."""

from __future__ import annotations

import gc
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

LOGGER = logging.getLogger("depth_estimation")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_callable(
    function: Any,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, float]:
    """Mede tempo de uma inferência, excluindo preparação do tensor."""
    dummy = torch.randn(*input_shape, device=device)
    with torch.no_grad():
        for _ in range(max(0, warmup)):
            function(dummy)
    _synchronize(device)
    durations: list[float] = []
    with torch.no_grad():
        for _ in range(max(1, runs)):
            start = time.perf_counter()
            function(dummy)
            _synchronize(device)
            durations.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(durations)
    return {
        "mean_latency_ms": float(values.mean()),
        "std_latency_ms": float(values.std()),
        "median_latency_ms": float(np.median(values)),
        "p95_latency_ms": float(np.percentile(values, 95)),
        "fps": float(1000.0 / values.mean()),
        "runs": int(runs),
    }


def process_memory_mb() -> float:
    """RSS do processo em MB."""
    return float(psutil.Process(os.getpid()).memory_info().rss / 1024**2)


def cuda_peak_memory_mb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated(device) / 1024**2)


def export_onnx(
    model: torch.nn.Module,
    output_path: str | Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 518, 518),
) -> Path:
    """Exporta o wrapper para ONNX; requer ``onnx`` instalado."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Exportação ONNX requer o pacote 'onnx'.") from exc
    dummy = torch.randn(*input_shape)
    model.eval()
    torch.onnx.export(
        model,
        dummy,
        str(output),
        input_names=["images"],
        output_names=["relative_depth"],
        dynamic_axes={"images": {0: "batch", 2: "height", 3: "width"}, "relative_depth": {0: "batch", 1: "height", 2: "width"}},
        opset_version=17,
    )
    return output


def benchmark_onnx(
    model_path: str | Path,
    input_shape: tuple[int, int, int, int],
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, Any]:
    """Executa benchmark com ONNX Runtime CPU."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("ONNX Runtime não está instalado.") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, psutil.cpu_count() // 2)
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    dummy = np.random.randn(*input_shape).astype(np.float32)
    input_name = session.get_inputs()[0].name
    for _ in range(max(0, warmup)):
        session.run(None, {input_name: dummy})
    durations: list[float] = []
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        session.run(None, {input_name: dummy})
        durations.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(durations)
    return {
        "mean_latency_ms": float(values.mean()),
        "std_latency_ms": float(values.std()),
        "median_latency_ms": float(np.median(values)),
        "p95_latency_ms": float(np.percentile(values, 95)),
        "fps": float(1000.0 / values.mean()),
        "runs": int(runs),
        "backend": "onnxruntime_cpu",
        "input_shape": list(input_shape),
    }


def benchmark_openvino(
    model_path: str | Path,
    input_shape: tuple[int, int, int, int],
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, Any]:
    """Executa benchmark com OpenVINO CPU, quando disponível."""
    try:
        import openvino as ov
    except ImportError as exc:
        raise RuntimeError("OpenVINO não está instalado.") from exc
    core = ov.Core()
    model = core.read_model(str(model_path))
    compiled = core.compile_model(model, "CPU")
    dummy = np.random.randn(*input_shape).astype(np.float32)
    for _ in range(max(0, warmup)):
        compiled(dummy)
    durations: list[float] = []
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        compiled(dummy)
        durations.append((time.perf_counter() - start) * 1000.0)
    values = np.asarray(durations)
    return {
        "mean_latency_ms": float(values.mean()),
        "std_latency_ms": float(values.std()),
        "median_latency_ms": float(np.median(values)),
        "p95_latency_ms": float(np.percentile(values, 95)),
        "fps": float(1000.0 / values.mean()),
        "runs": int(runs),
        "backend": "openvino_cpu",
        "input_shape": list(input_shape),
    }


def cleanup_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
