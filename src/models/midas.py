"""Adapter do MiDaS v2.1 Small oficial sobre o snapshot local do projeto."""

from __future__ import annotations

import hashlib
import math
import os
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

OFFICIAL_URL = (
    "https://github.com/isl-org/MiDaS/releases/download/v2_1/"
    "midas_v21_small_256.pt"
)
OFFICIAL_SHA256 = "70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MIDAS_ROOT = PROJECT_ROOT / "third_party" / "MiDaS"
GEFFNET_ROOT = PROJECT_ROOT / "third_party" / "gen-efficientnet-pytorch"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_official_weights(destination: Path) -> Path:
    """Baixa o release oficial uma vez e valida sua identidade."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    try:
        urllib.request.urlretrieve(OFFICIAL_URL, temporary)
        actual = _sha256(temporary)
        if actual != OFFICIAL_SHA256:
            raise RuntimeError(
                "SHA-256 inesperado para o checkpoint MiDaS Small: "
                f"esperado {OFFICIAL_SHA256}, obtido {actual}."
            )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


class MidasSmall(nn.Module):
    """MiDaS v2.1 Small oficial, com saída de profundidade relativa inversa.

    O checkpoint e o código de rede são os publicados por ``isl-org/MiDaS``.
    A entrada do projeto é RGB em ``[0, 1]``; a saída mantém o contrato comum
    ``[B, H, W]`` e representa profundidade inversa relativa.
    """

    def __init__(
        self,
        pretrained: bool = True,
        input_size: tuple[int, int] = (256, 320),
        weights_path: str | None = None,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        device: str = "cpu",
    ) -> None:
        super().__init__()
        self.model_name = "midas_v21_small_256"
        self.encoder = "efficientnet_lite3"
        self.input_size = tuple(input_size)
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

        if str(MIDAS_ROOT) not in sys.path:
            sys.path.insert(0, str(MIDAS_ROOT))
        if str(GEFFNET_ROOT) not in sys.path:
            sys.path.insert(0, str(GEFFNET_ROOT))
        try:
            from midas.midas_net_custom import MidasNet_small
        except ImportError as exc:
            raise RuntimeError(
                "Código oficial do MiDaS não encontrado em third_party/MiDaS."
            ) from exc

        checkpoint_path: Path | None = None
        if pretrained:
            checkpoint_path = (
                Path(weights_path).expanduser().resolve()
                if weights_path
                else PROJECT_ROOT / "weights" / "midas_v21_small_256.pt"
            )
            if not checkpoint_path.is_file():
                _download_official_weights(checkpoint_path)
            actual = _sha256(checkpoint_path)
            if actual != OFFICIAL_SHA256:
                raise RuntimeError(
                    "SHA-256 inesperado para o checkpoint MiDaS Small: "
                    f"esperado {OFFICIAL_SHA256}, obtido {actual}."
                )


        self.model = MidasNet_small(
            path=str(checkpoint_path) if checkpoint_path is not None else None,
            features=64,
            backbone="efficientnet_lite3",
            exportable=True,
            non_negative=True,
            blocks={"expand": True},
        )
        self.to(device)
        self.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Executa RGB em [0, 1] e retorna profundidade relativa [B, H, W]."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Entrada esperada [B,3,H,W], recebida {tuple(images.shape)}")
        original_size = images.shape[-2:]
        resized = F.interpolate(
            images,
            size=self.input_size,
            mode="bicubic",
            align_corners=False,
        )
        padded_height = math.ceil(resized.shape[-2] / 32) * 32
        padded_width = math.ceil(resized.shape[-1] / 32) * 32
        if (padded_height, padded_width) != resized.shape[-2:]:
            resized = F.pad(
                resized,
                (
                    0,
                    padded_width - resized.shape[-1],
                    0,
                    padded_height - resized.shape[-2],
                ),
                mode="replicate",
            )
        normalized = (resized - self.mean.to(resized)) / self.std.to(resized)
        with torch.no_grad():
            depth = self.model(normalized)
        if depth.ndim == 4:
            depth = depth.squeeze(1)
        if depth.shape[-2:] != original_size:
            depth = F.interpolate(
                depth[:, None], size=original_size, mode="bilinear", align_corners=False
            )[:, 0]
        return depth


__all__ = ["MidasSmall", "OFFICIAL_SHA256", "OFFICIAL_URL"]
