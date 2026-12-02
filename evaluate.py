#!/usr/bin/env python3
"""Avaliação métrica do Depth Anything V2 no NYU Depth V2 labeled."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from src.data import create_dataloader, create_dataset
from src.evaluation import DepthEvaluator, fit_metric_calibrator
from src.models import SUPPORTED_MODELS, create_model, resolve_model_config
from src.utils import get_device, load_config, set_seed, setup_logging
from src.visualization import plot_distance_metrics, save_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--calibration-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    parser.add_argument("--no-visualizations", action="store_true")
    return parser.parse_args()


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(args.device or config.get("project", {}).get("device", "auto"))
    output_dir = Path(args.output_dir or config["evaluation"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging("INFO", str(output_dir / "evaluate.log"))
    logger = __import__("logging").getLogger("depth_estimation")
    logger.info("Dispositivo: %s", device)

    model_config = resolve_model_config(config, args.model)
    model_config["device"] = str(device)
    model = create_model({"model": model_config})
    model_name = model_config["name"]

    calibration_config = config.get("calibration", {})
    calibration_samples = args.calibration_samples or int(
        calibration_config.get("max_samples", 200)
    )
    calibration_dataset = create_dataset(config, split="calibration")
    calibration_dataset.indices = calibration_dataset.indices[:calibration_samples]
    calibration_loader = create_dataloader(calibration_dataset, config)
    calibrator = fit_metric_calibrator(
        model,
        calibration_loader,
        device,
        min_depth=float(config["evaluation"]["min_depth"]),
        max_depth=float(config["evaluation"]["max_depth"]),
        max_samples=calibration_samples,
        seed=seed,
    )
    calibrator.save(output_dir / "calibrator.json")

    dataset = create_dataset(config, split=args.split)
    if args.num_samples:
        dataset.indices = dataset.indices[: args.num_samples]
    loader = create_dataloader(dataset, config)
    evaluator = DepthEvaluator(
        model,
        device,
        calibrator=calibrator,
        min_depth=float(config["evaluation"]["min_depth"]),
        max_depth=float(config["evaluation"]["max_depth"]),
        distance_bins=[tuple(values) for values in config["evaluation"]["distance_bins"]],
    )
    visualization_dir = output_dir / "visualizations"
    callback = None
    if config["evaluation"].get("save_visualizations") and not args.no_visualizations:
        saved_count = 0

        def callback(sample: dict) -> None:
            nonlocal saved_count
            if saved_count < 10:
                save_comparison(
                    sample["image"],
                    sample["prediction"],
                    sample["ground_truth"],
                    visualization_dir / f"sample_{sample['source_index']:04d}.png",
                    f"NYU source index {sample['source_index']}",
                )
                saved_count += 1

    result = evaluator.evaluate_dataloader(loader, image_callback=callback)
    payload = {
        "protocol": {
            "model": model_name,
            "dataset": "nyu_depth_v2",
            "split": args.split,
            "seed": seed,
            "samples": len(dataset),
            "min_depth_m": config["evaluation"]["min_depth"],
            "max_depth_m": config["evaluation"]["max_depth"],
            "calibration_split": "calibration",
            "calibration_samples": calibration_samples,
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "device": str(device),
            },
        },
        **result.to_dict(),
        "calibrator": calibrator.to_dict(),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_csv(result.per_sample, output_dir / "per_sample_metrics.csv")
    distance_rows = [
        {"distance_bin": name, **values}
        for name, values in result.distance_metrics.items()
    ]
    write_csv(distance_rows, output_dir / "distance_metrics.csv")
    if result.distance_metrics:
        plot_distance_metrics(
            result.distance_metrics, output_dir / "metrics_by_distance.png"
        )
    logger.info("Métricas: %s", result.metrics)
    logger.info("Resultados em %s", output_dir)


if __name__ == "__main__":
    main()
