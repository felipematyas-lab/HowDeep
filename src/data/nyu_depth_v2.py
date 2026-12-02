"""Loader lazy do NYU Depth V2 labeled.mat."""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Any
import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

LOGGER = logging.getLogger("depth_estimation")


class NYUDepthV2Dataset(Dataset):
    """NYU Depth V2 labeled com splits offline determinísticos e sem vazamento."""

    SPLITS = ("calibration", "validation", "test")

    def __init__(
        self,
        path: str,
        split: str = "test",
        split_seed: int = 42,
        split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
        crop: tuple[int, int, int, int] = (45, 41, 471, 601),
        image_size: tuple[int, int] = (426, 560),
        min_depth: float = 0.1,
        max_depth: float = 10.0,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Dataset NYU não encontrado: {self.path}")
        if split not in self.SPLITS:
            raise ValueError(f"Split deve ser um de {self.SPLITS}, não {split!r}")
        if abs(sum(split_ratios) - 1.0) > 1e-6:
            raise ValueError("split_ratios deve somar 1.0")
        self.split = split
        self.crop = tuple(crop)
        self.image_size = tuple(image_size)
        self.min_depth = min_depth
        self.max_depth = max_depth
        self._file = h5py.File(self.path, "r")
        if "images" not in self._file or "depths" not in self._file:
            self._file.close()
            raise KeyError("O MAT deve conter os datasets 'images' e 'depths'")
        self.total_samples = int(self._file["images"].shape[0])
        self.indices = self._make_split_indices(split_seed, split_ratios)[split]
        LOGGER.info(
            "NYU Depth V2: %d amostras em split %s (seed=%d)",
            len(self.indices), split, split_seed,
        )

    def _make_split_indices(
        self, seed: int, ratios: tuple[float, float, float]
    ) -> dict[str, np.ndarray]:
        generator = np.random.default_rng(seed)
        shuffled = generator.permutation(self.total_samples)
        calibration_end = int(round(ratios[0] * self.total_samples))
        validation_end = calibration_end + int(round(ratios[1] * self.total_samples))
        return {
            "calibration": shuffled[:calibration_end],
            "validation": shuffled[calibration_end:validation_end],
            "test": shuffled[validation_end:],
        }

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict[str, Any]:
        source_index = int(self.indices[item])
        # O labeled.mat armazena os eixos espaciais em largura-altura:
        # images [N,3,W,H] e depths [N,W,H]. Reconstruo HxW antes do crop.
        image = np.asarray(self._file["images"][source_index]).transpose(2, 1, 0)
        depth = np.asarray(self._file["depths"][source_index], dtype=np.float32).T
        if image.shape[:2] != depth.shape:
            raise ValueError(
                f"Forma inconsistente no sample {source_index}: "
                f"image={image.shape}, depth={depth.shape}"
            )
        top, left, bottom, right = self.crop
        image = image[top:bottom, left:right]
        depth = depth[top:bottom, left:right]
        target_height, target_width = self.image_size
        if image.shape[:2] != (target_height, target_width):
            image = cv2.resize(
                image, (target_width, target_height), interpolation=cv2.INTER_CUBIC
            )
            depth = cv2.resize(
                depth, (target_width, target_height), interpolation=cv2.INTER_NEAREST
            )
        image = np.ascontiguousarray(image, dtype=np.float32) / 255.0
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        depth[(depth < self.min_depth) | (depth > self.max_depth)] = 0.0
        return {
            "image": torch.from_numpy(image).permute(2, 0, 1),
            "depth": torch.from_numpy(depth).unsqueeze(0),
            "index": source_index,
        }

    def close(self) -> None:
        file = getattr(self, "_file", None)
        if file is not None:
            try:
                if getattr(file.id, "valid", True):
                    file.close()
            except (OSError, RuntimeError, ValueError, TypeError):
                pass
            finally:
                self._file = None

    def __del__(self) -> None:
        self.close()


def create_nyu_depth_v2(config: dict[str, Any]) -> NYUDepthV2Dataset:
    dataset_config = config.get("dataset", config)
    return NYUDepthV2Dataset(
        path=dataset_config.get("path", "data/nyu_depth_v2_labeled.mat"),
        split=dataset_config.get("split", "test"),
        split_seed=dataset_config.get("split_seed", 42),
        split_ratios=tuple(dataset_config.get("split_ratios", (0.70, 0.15, 0.15))),
        crop=tuple(dataset_config.get("crop", (45, 41, 471, 601))),
        image_size=tuple(dataset_config.get("image_size", (426, 560))),
        min_depth=dataset_config.get("min_depth", 0.1),
        max_depth=dataset_config.get("max_depth", 10.0),
    )
