"""Leitura do HAMMER na versão do HuggingFace "Ruicheng/monocular-geometry-evaluation" (formato do MoGe).

Estrutura esperada depois de `unzip HAMMER.zip`:

    HAMMER/
      .index.txt                 uma linha por amostra (caminho relativo da pasta)
      <amostra>/image.jpg        RGB
      <amostra>/depth.png        profundidade, PNG 16 bits com codificação LOGARÍTMICA
      <amostra>/meta.json        {"intrinsics": 3x3}  (opcional aqui)

Decodificação do depth.png (mesma do `read_depth` do MoGe):
    texto PNG 'near' e 'far';  t = (v - 1) / 65533;  profundidade = near**(1-t) * far**t
    v == 0 -> sem medida (NaN);  v == 65535 -> infinito.

Se a estrutura real for diferente, `find_instances` diz o que encontrou.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_NAMES = ("image.jpg", "image.jpeg", "image.png")
FAR_FINITE = 1000.0           # +inf (nada à vista) vira "muito longe", mas válido


def decode_depth(path: str | Path) -> np.ndarray:
    """depth.png -> float32 HxW; NaN = sem medida, +inf = infinito."""
    img = Image.open(path)
    img.load()
    v = np.array(img)
    if v.dtype != np.uint16:
        raise ValueError(f"{path}: esperado PNG de 16 bits, veio {v.dtype} (modo {img.mode})")
    if "near" in img.info and "far" in img.info:
        near, far = float(img.info["near"]), float(img.info["far"])
        t = (v.astype(np.float64) - 1.0) / 65533.0
        d = near ** (1.0 - t) * far ** t
        d[v == 0] = np.nan
        d[v == 65535] = np.inf
    else:                      # PNG de 16 bits comum (ex.: milímetros): 0 = sem medida
        d = v.astype(np.float64)
        d[v == 0] = np.nan
    if "unit" in img.info:     # campo legado do MoGe
        d = d * float(img.info["unit"])
    return d.astype(np.float32)


def find_instances(root: str | Path, depth_file: str = "depth.png") -> list[tuple[float, Path, Path]]:
    """Lista (índice, rgb_path, depth_path) na ordem do .index.txt (ou ordem alfabética)."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"Pasta não encontrada: {root}")
    index = root / ".index.txt"
    if not index.is_file():
        found = sorted(root.rglob(".index.txt"))
        index = found[0] if found else None
    if index is not None:
        base = index.parent
        dirs = [base / n.strip() for n in index.read_text(encoding="utf-8").splitlines() if n.strip()]
    else:
        dirs = sorted({p.parent for p in root.rglob(depth_file)})
    items = []
    for d in dirs:
        rgb = next((d / n for n in IMAGE_NAMES if (d / n).is_file()), None)
        if rgb is not None and (d / depth_file).is_file():
            items.append((float(len(items)), rgb, d / depth_file))
    if not items:
        sample = [str(p.relative_to(root)) for p in sorted(root.rglob("*"))[:25]]
        raise SystemExit(
            f"Nenhuma amostra (pasta com {IMAGE_NAMES[0]} + {depth_file}) em {root}.\n"
            f"Primeiros arquivos encontrados:\n  " + "\n  ".join(sample or ["(pasta vazia)"]) +
            "\nSe a estrutura for outra, me envie essa lista.")
    return items


def detect_unit(items, samples: int = 8) -> tuple[float, float]:
    """Metros por unidade do depth.png. Heurística: p99 mediano > 50 -> milímetros.

    Retorna (unidade, p99 mediano). Passe --depth-unit para forçar.
    """
    picks = [items[int(i)] for i in np.linspace(0, len(items) - 1, min(samples, len(items)))]
    p99 = []
    for _, _, dp in picks:
        d = decode_depth(dp)
        d = d[np.isfinite(d) & (d > 0)]
        if d.size:
            p99.append(float(np.percentile(d, 99)))
    if not p99:
        raise SystemExit("Nenhum pixel de profundidade válido nas amostras testadas.")
    med = float(np.median(p99))
    return (0.001 if med > 50 else 1.0), med


def hfov_from_meta(meta_path: Path, width: int) -> float | None:
    """Campo de visão horizontal (graus) a partir de meta.json["intrinsics"].

    Aceita intrinsics normalizadas pela largura (fx ~ 0.5-2, convenção do MoGe) ou em pixels.
    """
    if not meta_path.is_file():
        return None
    try:
        fx = float(np.array(json.loads(meta_path.read_text())["intrinsics"], dtype=np.float64)[0, 0])
        hfov = math.degrees(2 * math.atan(0.5 / fx if fx < 3 else width / (2 * fx)))
    except (KeyError, ValueError, IndexError, json.JSONDecodeError):
        return None
    return hfov if 20 < hfov < 130 else None


def make_loader(root: Path, unit: float, max_width: int | None = 960):
    """loader(item) para eval_tum.evaluate: RGB, profundidade em metros (NaN = sem medida) e FOV."""
    root = Path(root)

    def loader(item) -> dict:
        _, rgb_path, depth_path = item
        bgr = cv2.imread(str(rgb_path))
        if bgr is None:
            raise ValueError(f"Não consegui ler a imagem {rgb_path}")
        gt = decode_depth(depth_path) * np.float32(unit)
        gt[np.isinf(gt)] = FAR_FINITE
        h, w = bgr.shape[:2]
        hfov = hfov_from_meta(rgb_path.parent / "meta.json", w)
        if gt.shape != (h, w):                              # alinha a profundidade ao RGB
            gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
        if max_width and w > max_width:                     # acelera modelo e vídeo
            s = max_width / w
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            gt = cv2.resize(gt, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        try:
            name = str(rgb_path.parent.relative_to(root))
        except ValueError:
            name = str(rgb_path.parent)
        return {"bgr": bgr, "gt": gt, "hfov": hfov, "name": name}

    return loader
