#!/usr/bin/env python3
"""Edge profiling: resolução x backend, FPS, latência, memória e exportação."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import torch

from src.models import SUPPORTED_MODELS, create_model, resolve_model_config
from src.profiling import (
    benchmark_callable,
    benchmark_onnx,
    benchmark_openvino,
    cleanup_memory,
    cuda_peak_memory_mb,
    export_onnx,
    process_memory_mb,
)
from src.utils import get_device, load_config, set_seed, setup_logging
from src.visualization import plot_profiling


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument(
        "--backends", nargs="+", default=None,
        choices=["pytorch", "onnx_cpu", "openvino_cpu"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config.get("project", {}).get("seed", 42)))
    device = get_device(args.device or config.get("project", {}).get("device", "auto"))
    profile_config = config["profiling"]
    output_dir = Path(args.output_dir or profile_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging("INFO", str(output_dir / "profiling.log"))
    logger = logging.getLogger("depth_estimation")
    warmup = args.warmup if args.warmup is not None else int(profile_config["warmup"])
    runs = args.runs if args.runs is not None else int(profile_config["runs"])
    backends = args.backends or profile_config["backends"]

    model_config = resolve_model_config(config, args.model)
    model_config["device"] = str(device)
    model = create_model({"model": model_config})
    model_name = model_config["name"]
    rows: list[dict] = []
    export_dir = output_dir / "exported"
    export_dir.mkdir(parents=True, exist_ok=True)

    for width, height in profile_config["resolutions"]:
        shape = (1, 3, int(height), int(width))
        if "pytorch" in backends:
            original_size = model.input_size
            model.input_size = (int(height), int(width))
            result = benchmark_callable(model, shape, device, warmup, runs)
            model.input_size = original_size
            rows.append(
                {
                    "label": f"pytorch_{width}x{height}",
                    "backend": "pytorch",
                    "resolution": f"{width}x{height}",
                    **result,
                    "rss_mb": process_memory_mb(),
                    "cuda_peak_mb": cuda_peak_memory_mb(device),
                }
            )

        if "onnx_cpu" in backends:
            onnx_path = export_dir / f"{model_name}_{width}x{height}.onnx"
            original_size = model.input_size
            try:
                model.input_size = (int(height), int(width))
                export_onnx(model, onnx_path, shape)
                result = benchmark_onnx(onnx_path, shape, warmup, runs)
                rows.append(
                    {
                        "label": f"onnx_cpu_{width}x{height}",
                        "backend": "onnxruntime_cpu",
                        "resolution": f"{width}x{height}",
                        **result,
                        "rss_mb": process_memory_mb(),
                        "cuda_peak_mb": cuda_peak_memory_mb(device),
                    }
                )
            except Exception as exc:
                logger.warning("ONNX indisponível em %dx%d: %s", width, height, exc)
                rows.append(
                    {
                        "label": f"onnx_cpu_{width}x{height}",
                        "backend": "onnxruntime_cpu",
                        "resolution": f"{width}x{height}",
                        "status": "unavailable",
                        "error": str(exc),
                    }
                )
            finally:
                model.input_size = original_size

        if "openvino_cpu" in backends:
            ov_path = export_dir / f"{model_name}_{width}x{height}.xml"
            original_size = model.input_size
            try:
                model.input_size = (int(height), int(width))
                export_onnx(model, ov_path.with_suffix(".onnx"), shape)
                import openvino as ov
                ov_model = ov.Core().read_model(str(ov_path.with_suffix(".onnx")))
                ov.save_model(ov_model, str(ov_path), compress_to_fp16=False)
                result = benchmark_openvino(ov_path, shape, warmup, runs)
                rows.append(
                    {
                        "label": f"openvino_cpu_{width}x{height}",
                        "backend": "openvino_cpu",
                        "resolution": f"{width}x{height}",
                        **result,
                        "rss_mb": process_memory_mb(),
                        "cuda_peak_mb": cuda_peak_memory_mb(device),
                    }
                )
            except Exception as exc:
                logger.warning("OpenVINO indisponível em %dx%d: %s", width, height, exc)
                rows.append(
                    {
                        "label": f"openvino_cpu_{width}x{height}",
                        "backend": "openvino_cpu",
                        "resolution": f"{width}x{height}",
                        "status": "unavailable",
                        "error": str(exc),
                    }
                )
            finally:
                model.input_size = original_size
        cleanup_memory(device)

    payload = {
        "model": model_name,
        "device": str(device),
        "warmup": warmup,
        "runs": runs,
        "results": rows,
        "note": "Backends indisponíveis permanecem na tabela com status e erro.",
    }
    (output_dir / "profile_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "profile_results.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    valid_rows = [row for row in rows if row.get("status") != "unavailable"]
    if valid_rows:
        plot_profiling(valid_rows, output_dir / "profiling.png")
    logger.info("Profiling concluído: %s", output_dir)


if __name__ == "__main__":
    main()
