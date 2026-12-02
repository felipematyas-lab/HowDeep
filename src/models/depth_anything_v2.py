"""Wrapper estrito do Depth Anything V2 Small (encoder ``vits``)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

OFFICIAL_URL = (
    "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/"
    "resolve/main/depth_anything_v2_vits.pth"
)
FEATURES = 64
OUT_CHANNELS = [48, 96, 192, 384]


class DepthAnythingV2Small(nn.Module):
    """Modelo oficial que produz profundidade relativa.

    A conversão para metros é feita por :mod:`src.evaluation.calibration`.
    """

    def __init__(
        self,
        pretrained: bool = True,
        input_size: tuple[int, int] = (518, 518),
        weights_path: str | None = None,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.model_name = "depth_anything_v2_small"
        self.encoder = "vits"
        self.input_size = tuple(input_size)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)
        try:
            from depth_anything_v2.dpt import DepthAnythingV2 as OfficialModel
        except ImportError as exc:
            raise RuntimeError(
                "Depth Anything V2 oficial não encontrado. Instale "
                "`depth-anything-v2==0.1.0`."
            ) from exc

        self.model = OfficialModel(
            encoder=self.encoder,
            features=FEATURES,
            out_channels=OUT_CHANNELS,
        )
        if pretrained:
            self.load_official_weights(weights_path)
        self.to(device)
        self.eval()

    def load_official_weights(self, weights_path: str | None = None) -> None:
        """Carrega pesos oficiais; nunca aceita fallback aleatório silencioso."""
        try:
            if weights_path:
                checkpoint = torch.load(
                    Path(weights_path), map_location="cpu", weights_only=True
                )
            else:
                checkpoint = torch.hub.load_state_dict_from_url(
                    OFFICIAL_URL, map_location="cpu", progress=True
                )
            self.model.load_state_dict(checkpoint, strict=True)
        except Exception as exc:
            raise RuntimeError(
                "Não foi possível carregar pesos oficiais do Depth Anything V2. "
                "Verifique a rede/cache ou informe `model.weights_path`."
            ) from exc

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Executa RGB em [0, 1] e retorna profundidade relativa [B, H, W]."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Entrada esperada [B,3,H,W], recebida {tuple(images.shape)}")
        original_size = images.shape[-2:]
        normalized = (images - self.mean.to(images)) / self.std.to(images)
        resized = F.interpolate(
            normalized, size=self.input_size, mode="bilinear", align_corners=False
        )
        # O encoder DINOv2 exige dimensões múltiplas de 14.
        padded_height = math.ceil(resized.shape[-2] / 14) * 14
        padded_width = math.ceil(resized.shape[-1] / 14) * 14
        padded = F.pad(
            resized,
            (0, padded_width - resized.shape[-1], 0, padded_height - resized.shape[-2]),
            mode="reflect",
        )
        with torch.no_grad():
            depth = self.model(padded)
        if depth.ndim == 4:
            depth = depth.squeeze(1)
        depth = depth[:, : resized.shape[-2], : resized.shape[-1]]
        if depth.shape[-2:] != original_size:
            depth = F.interpolate(
                depth[:, None], size=original_size, mode="bilinear", align_corners=False
            )[:, 0]
        return depth
