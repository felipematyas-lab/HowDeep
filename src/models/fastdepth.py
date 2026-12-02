"""Adapter do FastDepth pruned oficial usando o snapshot MIT publicado."""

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
from torch.optim.sgd import SGD

OFFICIAL_URL = (
    "http://datasets.lids.mit.edu/fastdepth/results/"
    "mobilenet-nnconv5dw-skipadd-pruned.pth.tar"
)
# Espelho de um fork direto do repositório oficial, usado porque o host MIT
# está indisponível. O conteúdo reproduz as métricas publicadas no README.
MIRROR_URL = (
    "https://raw.githubusercontent.com/beihaixingchen/fast-depth/master/"
    "best_result.pth.tar"
)
OFFICIAL_SHA256 = "6bcaed246a9424f3c9cf16e554529a87e98cc72c3e93080ce3f77631974665b0"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FASTDEPTH_ROOT = PROJECT_ROOT / "third_party" / "fast-depth"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metric_depth_to_inverse(
    metric_depth: torch.Tensor, min_depth: float = 0.1
) -> torch.Tensor:
    """Converte profundidade métrica válida em inversa, marcando inválidos como NaN.

    A camada final oficial usa ReLU e pode produzir zero em pixels sem
    profundidade válida. Converter zero diretamente em ``1e-6 m`` criava
    outliers de ``1e6`` na inversa, corrompiendo a regressão global.
    Profundidades abaixo do mínimo aceito pelo protocolo também são inválidas.
    """
    valid = torch.isfinite(metric_depth) & (metric_depth >= min_depth)
    safe_depth = torch.where(valid, metric_depth, torch.ones_like(metric_depth))
    inverse = 1.0 / safe_depth
    return torch.where(valid, inverse, torch.full_like(inverse, torch.nan))


def _download_checkpoint(destination: Path) -> Path:
    """Obtém o snapshot publicado, validando o hash em qualquer origem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    errors: list[str] = []
    for url in (OFFICIAL_URL, MIRROR_URL):
        try:
            urllib.request.urlretrieve(url, temporary)
            actual = _sha256(temporary)
            if actual != OFFICIAL_SHA256:
                raise RuntimeError(
                    "SHA-256 inesperado para o checkpoint FastDepth: "
                    f"esperado {OFFICIAL_SHA256}, obtido {actual}."
                )
            os.replace(temporary, destination)
            return destination
        except Exception as exc:  # pragma: no cover - depende de rede
            errors.append(f"{url}: {exc}")
            if temporary.exists():
                temporary.unlink()
    raise RuntimeError(
        "Não foi possível obter o checkpoint FastDepth oficial. "
        + " | ".join(errors)
    )


def _load_legacy_checkpoint(path: Path) -> dict:
    """Carrega o pickle legado depois de auditar/hash e descartar o optimizer."""
    if str(FASTDEPTH_ROOT) not in sys.path:
        sys.path.insert(0, str(FASTDEPTH_ROOT))
    try:
        import metrics as official_metrics
        import models as official_models
    except ImportError as exc:
        raise RuntimeError(
            "Código oficial do FastDepth não encontrado em third_party/fast-depth."
        ) from exc

    original_setstate = SGD.__setstate__

    def compatible_setstate(self: SGD, state: dict) -> None:
        if "defaults" not in self.__dict__:
            self.__dict__["defaults"] = {
                "lr": 0.001,
                "momentum": 0,
                "dampening": 0,
                "weight_decay": 0,
                "nesterov": False,
            }
        original_setstate(self, state)

    SGD.__setstate__ = compatible_setstate
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(
            "Não foi possível desserializar o checkpoint FastDepth oficial."
        ) from exc
    finally:
        SGD.__setstate__ = original_setstate

    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError("Checkpoint FastDepth com estrutura inesperada.")
    model = checkpoint["model"]
    if model.__class__.__name__ != "MobileNetSkipAdd":
        raise RuntimeError(
            "Checkpoint FastDepth não contém a classe oficial MobileNetSkipAdd."
        )
    return {
        "model": model,
        "epoch": checkpoint.get("epoch"),
        "official_metrics": official_metrics,
        "official_models": official_models,
    }


class FastDepthOfficial(nn.Module):
    """FastDepth pruned oficial (MobileNet-NNConv5dw + skip-add).

    O modelo oficial retorna profundidade em metros. Para manter o mesmo 
    contrato de profundidade relativa inversa dos outros adapters, a saída
    é convertida para ``1 / profundidade_em_metros``.
    """

    def __init__(
        self,
        pretrained: bool = True,
        input_size: tuple[int, int] = (224, 224),
        weights_path: str | None = None,
        device: str = "cpu",
        min_depth: float = 0.1,
    ) -> None:
        super().__init__()
        self.model_name = "fastdepth_mobilenet_nnconv5dw_skipadd_pruned"
        self.input_size = tuple(input_size)
        self.min_depth = float(min_depth)

        if str(FASTDEPTH_ROOT) not in sys.path:
            sys.path.insert(0, str(FASTDEPTH_ROOT))
        try:
            from models import MobileNetSkipAdd
        except ImportError as exc:
            raise RuntimeError(
                "Código oficial do FastDepth não encontrado em third_party/fast-depth."
            ) from exc

        if pretrained:
            checkpoint_path = (
                Path(weights_path).expanduser().resolve()
                if weights_path
                else PROJECT_ROOT
                / "weights"
                / "mobilenet-nnconv5dw-skipadd-pruned.pth.tar"
            )
            if not checkpoint_path.is_file():
                _download_checkpoint(checkpoint_path)
            actual = _sha256(checkpoint_path)
            if actual != OFFICIAL_SHA256:
                raise RuntimeError(
                    "SHA-256 inesperado para o checkpoint FastDepth: "
                    f"esperado {OFFICIAL_SHA256}, obtido {actual}."
                )
            legacy = _load_legacy_checkpoint(checkpoint_path)
           
            self.model = legacy["model"]
            self.checkpoint_epoch = legacy["epoch"]
        else:
            self.model = MobileNetSkipAdd((224, 224), pretrained=False)
            self.checkpoint_epoch = None
        self.to(device)
        self.eval()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Executa RGB em [0, 1] e retorna profundidade inversa relativa."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Entrada esperada [B,3,H,W], recebida {tuple(images.shape)}")
        original_size = images.shape[-2:]
        resized = F.interpolate(
            images,
            size=self.input_size,
            mode="bilinear",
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
        with torch.no_grad():
            metric_depth = self.model(resized)
        if metric_depth.ndim == 4:
            metric_depth = metric_depth.squeeze(1)
        if metric_depth.shape[-2:] != original_size:
            metric_depth = F.interpolate(
                metric_depth[:, None],
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )[:, 0]
        return _metric_depth_to_inverse(metric_depth, self.min_depth)


__all__ = [
    "FastDepthOfficial",
    "MIRROR_URL",
    "OFFICIAL_SHA256",
    "OFFICIAL_URL",
    "_metric_depth_to_inverse",
]
