#!/usr/bin/env python3
"""Stress testing do Depth Anything V2 no NYU Depth V2 labeled."""
from __future__ import annotations
import argparse
import csv
import json
import logging
import time
from pathlib import Path
import numpy as np
import torch
from src.data import create_dataloader, create_dataset
from src.evaluation import MetricCalibrator, MetricsAccumulator, fit_metric_calibrator
from src.models import SUPPORTED_MODELS, create_model, resolve_model_config
from src.robustness import CORRUPTIONS
from src.utils import get_device, load_config, set_seed, setup_logging
from src.visualization import plot_robustness, save_rgb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--calibration-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model", choices=SUPPORTED_MODELS, default=None)
    parser.add_argument("--corruptions", nargs="+", default=None, choices=list(CORRUPTIONS))
    return parser.parse_args()


def evaluate_condition(
    model: torch.nn.Module,
    loader: object,
    calibrator: MetricCalibrator,
    device: torch.device,
    transform: object = None,
) -> tuple[dict, list[np.ndarray]]:
    accumulator = MetricsAccumulator(0.1, 10.0)
    latencies: list[float] = []
    examples: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            if transform is not None:
                corrupted = [
                    torch.from_numpy(
                        np.ascontiguousarray(
                            transform(image.cpu().numpy().transpose(1, 2, 0))
                        )
                    )
                    for image in images
                ]
                images = torch.stack(corrupted).permute(0, 3, 1, 2).to(device)
            start = time.perf_counter()
            relative = model(images)
            prediction = calibrator.transform_tensor(relative)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies.append(((time.perf_counter() - start) * 1000.0) / len(images))
            pred = prediction.cpu().numpy()
            gt = batch["depth"].squeeze(1).numpy()
            for sample_prediction, sample_gt in zip(pred, gt):
                accumulator.update(sample_prediction, sample_gt)
            if len(examples) < 3:
                examples.extend(images[: 3 - len(examples)].cpu().numpy())
    metrics = accumulator.compute().to_dict()
    metrics["mean_latency_ms"] = float(np.mean(latencies))
    metrics["fps"] = float(1000.0 / metrics["mean_latency_ms"])
    return metrics, examples


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(args.device or config.get("project", {}).get("device", "auto"))
    robustness_config = config["robustness"]
    output_dir = Path(args.output_dir or robustness_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging("INFO", str(output_dir / "robustness.log"))
    logger = logging.getLogger("depth_estimation")
    model_config = resolve_model_config(config, args.model)
    model_config["device"] = str(device)
    model = create_model({"model": model_config})
    model_name = model_config["name"]
    calibration_samples = args.calibration_samples or int(
        config.get("calibration", {}).get("max_samples", 200)
    )
    calibration_dataset = create_dataset(config, split="calibration")
    calibration_dataset.indices = calibration_dataset.indices[:calibration_samples]
    calibrator = fit_metric_calibrator(
        model, create_dataloader(calibration_dataset, config), device,
        max_samples=calibration_samples, seed=seed,
    )
    calibrator.save(output_dir / "calibrator.json")
    dataset = create_dataset(config, split="test")
    sample_count = args.num_samples or int(robustness_config.get("num_samples", 100))
    dataset.indices = dataset.indices[:sample_count]
    loader = create_dataloader(dataset, config)
    clean_metrics, clean_examples = evaluate_condition(model, loader, calibrator, device)
    rows: list[dict] = []
    plot_data: dict[str, list[dict]] = {}
    example_dir = output_dir / "examples"
    for example_index, example in enumerate(clean_examples):
        save_rgb(example, example_dir / f"clean_{example_index:02d}.png")
    selected = args.corruptions or list(robustness_config["corruptions"])
    for corruption_name in selected:
        function = CORRUPTIONS[corruption_name]
        severities = robustness_config["corruptions"][corruption_name]
        plot_data[corruption_name] = []
        for severity_index, severity in enumerate(severities):
            np.random.seed(seed + severity_index)
            transform = lambda image, fn=function, value=severity: fn(image, value)
            metrics, examples = evaluate_condition(
                model, loader, calibrator, device, transform
            )
            row = {
                "corruption": corruption_name,
                "severity_index": severity_index + 1,
                "severity": severity,
                **metrics,
                "abs_rel_degradation_percent": 100.0
                * (metrics["abs_rel"] - clean_metrics["abs_rel"])
                / max(clean_metrics["abs_rel"], 1e-12),
                "rmse_degradation_percent": 100.0
                * (metrics["rmse"] - clean_metrics["rmse"])
                / max(clean_metrics["rmse"], 1e-12),
            }
            rows.append(row)
            plot_data[corruption_name].append(row)
            if examples:
                save_rgb(
                    examples[0],
                    example_dir / f"{corruption_name}_severity_{severity_index + 1}.png",
                )
            logger.info(
                "%s severidade %s: AbsRel=%.4f RMSE=%.4f",
                corruption_name, severity, metrics["abs_rel"], metrics["rmse"],
            )
    payload = {
        "protocol": {
            "model": model_name,
            "dataset": "nyu_depth_v2",
            "split": "test",
            "samples": len(dataset),
            "seed": seed,
            "calibration_split": "calibration",
            "calibration_samples": calibration_samples,
            "clean": clean_metrics,
        },
        "results": rows,
    }
    (output_dir / "robustness_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "robustness_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_robustness(plot_data, output_dir / "robustness_degradation.png")
    logger.info("Robustez concluída: %s", output_dir)


if __name__ == "__main__":
    main()
