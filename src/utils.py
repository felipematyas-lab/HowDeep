"""Utilitários compartilhados de configuração, logging e reprodutibilidade."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Carrega um YAML de configuração e exige um mapa no nível raiz."""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de configuração não encontrado: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"A configuração deve ser um mapeamento YAML: {path}")
    return config


def save_config(config: dict[str, Any], config_path: str | Path) -> None:
    """Salva um mapa de configuração em YAML UTF-8."""
    path = Path(config_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, default_flow_style=False, allow_unicode=True)


def setup_logging(
    log_level: str = "INFO", log_file: str | Path | None = None
) -> logging.Logger:
    """Configura o logger do projeto sem duplicar handlers entre scripts."""
    level = getattr(logging, log_level.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Nível de log inválido: {log_level}")
    logger = logging.getLogger("depth_estimation")
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_file is not None:
        path = Path(log_file).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def set_seed(seed: int = 42) -> None:
    """Fixa as sementes para reproducibilidade entre execuções."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    """Seleciona CUDA, MPS ou CPU e valida dispositivos solicitados."""
    requested = str(device).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    try:
        selected = torch.device(requested)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"Dispositivo inválido: {device}") from exc
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA foi solicitado, mas não está disponível.")
    if selected.type == "mps" and not (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS foi solicitado, mas não está disponível.")
    return selected


def ensure_dir(path: str | Path) -> Path:
    """Cria um diretório e retorna seu caminho absoluto."""
    output = Path(path).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return output


__all__ = [
    "load_config",
    "save_config",
    "setup_logging",
    "set_seed",
    "get_device",
    "ensure_dir",
]
