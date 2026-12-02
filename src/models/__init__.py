"""Fábrica dos modelos monoculares suportados pelo estudo."""

from __future__ import annotations

from typing import Any

import torch

from .depth_anything_v2 import DepthAnythingV2Small
from .fastdepth import FastDepthOfficial
from .midas import MidasSmall

SUPPORTED_MODEL = "depth_anything_v2_small"
SUPPORTED_MODELS = (
    SUPPORTED_MODEL,
    "midas_v21_small_256",
    "fastdepth_mobilenet_nnconv5dw_skipadd_pruned",
)


def resolve_model_config(config: dict[str, Any], name: str | None = None) -> dict[str, Any]:
    """Resolve a configuração do modelo preservando o bloco ``model`` atual.

    Cada modelo pode ter um bloco específico em ``models``. O bloco legado
    ``model`` continua sendo a fonte de verdade do Depth Anything e o padrão
    de todos os scripts existentes.
    """
    selected = name or config.get("model", {}).get("name", SUPPORTED_MODEL)
    if selected not in SUPPORTED_MODELS:
        raise ValueError(
            f"Modelo não suportado: {selected}. Use um de {SUPPORTED_MODELS}."
        )
    resolved = dict(config.get("model", {}))
    model_profiles = config.get("models", {})
    if selected in model_profiles:
        resolved.update(dict(model_profiles[selected]))
    resolved["name"] = selected
    return resolved


def create_model(config: dict[str, Any]) -> torch.nn.Module:
    """Cria o modelo selecionado na seção ``model`` da configuração."""
    model_config = dict(config.get("model", config))
    name = model_config.get("name", SUPPORTED_MODEL)
    if name == SUPPORTED_MODEL:
        return DepthAnythingV2Small(
            pretrained=model_config.get("pretrained", True),
            input_size=tuple(model_config.get("input_size", (518, 518))),
            weights_path=model_config.get("weights_path"),
            mean=tuple(model_config.get("mean", (0.485, 0.456, 0.406))),
            std=tuple(model_config.get("std", (0.229, 0.224, 0.225))),
            device=model_config.get("device", "cpu"),
        )
    if name == "midas_v21_small_256":
        return MidasSmall(
            pretrained=model_config.get("pretrained", True),
            input_size=tuple(model_config.get("input_size", (256, 320))),
            weights_path=model_config.get("weights_path"),
            mean=tuple(model_config.get("mean", (0.485, 0.456, 0.406))),
            std=tuple(model_config.get("std", (0.229, 0.224, 0.225))),
            device=model_config.get("device", "cpu"),
        )
    if name == "fastdepth_mobilenet_nnconv5dw_skipadd_pruned":
        return FastDepthOfficial(
            pretrained=model_config.get("pretrained", True),
            input_size=tuple(model_config.get("input_size", (224, 224))),
            weights_path=model_config.get("weights_path"),
            device=model_config.get("device", "cpu"),
            min_depth=float(model_config.get("min_depth", 0.1)),
        )
    raise ValueError(
        f"Modelo não suportado: {name}. Use um de {SUPPORTED_MODELS}."
    )


__all__ = [
    "DepthAnythingV2Small",
    "FastDepthOfficial",
    "MidasSmall",
    "SUPPORTED_MODEL",
    "SUPPORTED_MODELS",
    "create_model",
    "resolve_model_config",
]
