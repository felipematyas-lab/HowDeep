"""Somente o dataset NYU Depth V2 é aceito pelo projeto."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from .nyu_depth_v2 import NYUDepthV2Dataset, create_nyu_depth_v2

SUPPORTED_DATASET = "nyu_depth_v2"


def create_dataset(
    config: dict[str, Any], split: str | None = None
) -> NYUDepthV2Dataset:
    dataset_config = dict(config.get("dataset", config))
    name = dataset_config.get("name", SUPPORTED_DATASET)
    if name != SUPPORTED_DATASET:
        raise ValueError(
            f"Dataset não suportado: {name}. O escopo exige {SUPPORTED_DATASET}."
        )
    if split is not None:
        dataset_config["split"] = split
    return create_nyu_depth_v2({"dataset": dataset_config})


def create_dataloader(
    dataset: Dataset,
    config: dict[str, Any],
    shuffle: bool = False,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> DataLoader:
    dataset_config = config.get("dataset", {})
    return DataLoader(
        dataset,
        batch_size=batch_size or dataset_config.get("batch_size", 1),
        shuffle=shuffle,
        num_workers=(
            dataset_config.get("num_workers", 0)
            if num_workers is None
            else num_workers
        ),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )


__all__ = [
    "NYUDepthV2Dataset",
    "SUPPORTED_DATASET",
    "create_dataset",
    "create_dataloader",
]
