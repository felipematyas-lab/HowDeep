"""Transformações controladas de degradação de domínio para RGB NYU."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

Transform = Callable[[np.ndarray], np.ndarray]
CORRUPTION_SEED = 42


def _generator() -> np.random.Generator:
    """Cria um gerador estável para cada transformação."""
    return np.random.default_rng(CORRUPTION_SEED)


def gaussian_noise(image: np.ndarray, severity: float = 0.05) -> np.ndarray:
    noise = _generator().normal(0.0, severity, image.shape)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def salt_pepper(image: np.ndarray, severity: float = 0.02) -> np.ndarray:
    output = image.copy()
    generator = _generator()
    mask = generator.random(image.shape[:2])
    output[mask < severity / 2] = 0.0
    output[(mask >= severity / 2) & (mask < severity)] = 1.0
    return output


def low_light(image: np.ndarray, severity: float = 0.4) -> np.ndarray:
    return np.clip(image * severity, 0.0, 1.0).astype(np.float32)


def motion_blur(image: np.ndarray, severity: int = 11) -> np.ndarray:
    size = max(3, int(severity) | 1)
    kernel = np.zeros((size, size), dtype=np.float32)
    kernel[size // 2, :] = 1.0 / size
    return cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)


def defocus_blur(image: np.ndarray, severity: int = 7) -> np.ndarray:
    size = max(3, int(severity) | 1)
    return cv2.GaussianBlur(image, (size, size), 0)


def contrast(image: np.ndarray, severity: float = 0.6) -> np.ndarray:
    mean = float(image.mean())
    return np.clip(mean + severity * (image - mean), 0.0, 1.0).astype(np.float32)


def fog(image: np.ndarray, severity: float = 0.4) -> np.ndarray:
    height = image.shape[0]
    vertical = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    fog_layer = np.full_like(image, 0.8)
    return np.clip(image * (1.0 - severity * vertical) + fog_layer * severity * vertical, 0.0, 1.0)


def rain(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    generator = _generator()
    output = image.copy()
    height, width = output.shape[:2]
    drops = max(1, int(severity * height * width * 0.001))
    for _ in range(drops):
        x = int(generator.integers(0, width))
        y = int(generator.integers(0, height))
        length = int(generator.integers(8, max(9, height // 8)))
        end_y = min(height - 1, y + length)
        output[y : end_y + 1, x, :] = np.array([0.8, 0.8, 0.92])
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def snow(image: np.ndarray, severity: float = 0.5) -> np.ndarray:
    generator = _generator()
    output = image.copy()
    height, width = output.shape[:2]
    flakes = max(1, int(severity * height * width * 0.001))
    for _ in range(flakes):
        x = int(generator.integers(0, width))
        y = int(generator.integers(0, height))
        radius = int(generator.integers(1, 4))
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        output[y0:y1, x0:x1, :] = 1.0
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def shadows(image: np.ndarray, severity: int = 3) -> np.ndarray:
    generator = _generator()
    output = image.copy()
    height, width = output.shape[:2]
    for _ in range(int(severity)):
        x1 = int(generator.integers(0, width))
        y1 = int(generator.integers(0, height))
        x2 = int(generator.integers(0, width))
        y2 = int(generator.integers(0, height))
        polygon = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)
        factor = float(generator.uniform(0.35, 0.7))
        output = np.where(mask[..., None] > 0, output * factor, output)
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def occlusions(image: np.ndarray, severity: int = 3) -> np.ndarray:
    generator = _generator()
    output = image.copy()
    height, width = output.shape[:2]
    for _ in range(int(severity)):
        block_width = int(width * float(generator.uniform(0.05, 0.20)))
        block_height = int(height * float(generator.uniform(0.05, 0.20)))
        x = int(generator.integers(0, max(1, width - block_width)))
        y = int(generator.integers(0, max(1, height - block_height)))
        output[y : y + block_height, x : x + block_width] = generator.random(
            (block_height, block_width, 3)
        )
    return output.astype(np.float32)


def lens_distortion(image: np.ndarray, severity: float = 0.1) -> np.ndarray:
    height, width = image.shape[:2]
    camera = np.array([[width, 0.0, width / 2], [0.0, width, height / 2], [0.0, 0.0, 1.0]], dtype=np.float32)
    distortion = np.array([severity, severity * 0.25, 0.0, 0.0, 0.0], dtype=np.float32)
    return cv2.undistort(image, camera, distortion)


CORRUPTIONS: dict[str, Transform] = {
    "gaussian_noise": gaussian_noise,
    "salt_pepper": salt_pepper,
    "low_light": low_light,
    "motion_blur": motion_blur,
    "defocus_blur": defocus_blur,
    "contrast": contrast,
    "fog": fog,
    "rain": rain,
    "snow": snow,
    "shadows": shadows,
    "occlusions": occlusions,
    "lens_distortion": lens_distortion,
}


def get_corruptions(config: dict) -> dict[str, Transform]:
    """Cria callables determinísticos por semente a partir da configuração."""
    import random

    robustness = config.get("robustness", {})
    random.seed(int(robustness.get("seed", 42)))
    np.random.seed(int(robustness.get("seed", 42)))
    result: dict[str, Transform] = {}
    for name, transform in CORRUPTIONS.items():
        severities = robustness.get("corruptions", {}).get(name)
        if not severities:
            continue
        severity = severities[0]
        result[name] = lambda image, fn=transform, value=severity: fn(image, value)
    return result


__all__ = ["CORRUPTIONS", "get_corruptions"]
