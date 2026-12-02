"""Leitura do TartanAir (formato oficial do `tartanair_tools`, esquerda apenas).

    <AMBIENTE>/<Easy|Hard>/P000/
        image_left/000000_left.png          RGB 640x480
        depth_left/000000_left_depth.npy    profundidade em METROS (array 640x480)
        pose_left.txt                       (não usado aqui)

Câmera (documentação oficial): FOV horizontal 90 graus (fx = fy = 320, cx = 320, cy = 240).
Céu e objetos "infinitos" têm um valor enorme (~1e4) em vez de infinito: aqui valem como muito longe.
A verdade vem do simulador (sem ruído de sensor), mas as imagens são sintéticas.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

HFOV_DEG = 90.0
FAR_FINITE = 1000.0           # tudo acima disso (céu) vira "muito longe", mas válido


def find_trajectory(path: str | Path) -> Path:
    """Aceita a pasta da trajetória (a que contém image_left/) ou uma pasta acima, se só houver uma."""
    p = Path(path)
    if not p.is_dir():
        raise SystemExit(f"Pasta não encontrada: {p}")
    if (p / "image_left").is_dir():
        return p
    found = sorted(d.parent for d in p.rglob("image_left") if d.is_dir())
    if len(found) == 1:
        return found[0]
    if not found:
        listing = [str(q.relative_to(p)) for q in sorted(p.rglob("*"))[:25]]
        raise SystemExit(f"Nenhuma pasta 'image_left' em {p}.\nPrimeiros arquivos encontrados:\n  "
                         + "\n  ".join(listing or ["(pasta vazia)"])
                         + "\nEsperado: <ambiente>/<Easy|Hard>/P000/image_left e depth_left.")
    raise SystemExit("Há várias trajetórias; aponte --seq para uma delas:\n  "
                     + "\n  ".join(str(d.relative_to(p)) for d in found[:20]))


def find_frames(traj: str | Path) -> list[tuple[float, Path, Path]]:
    """(índice, rgb, depth) em ordem de quadro; ignora quadros sem o npy de profundidade correspondente."""
    traj = Path(traj)
    images = sorted((traj / "image_left").glob("*_left.png"))
    items, missing = [], 0
    for img in images:
        fid = img.name.split("_")[0]
        depth = traj / "depth_left" / f"{fid}_left_depth.npy"
        if depth.is_file():
            items.append((float(len(items)), img, depth))
        else:
            missing += 1
    if not items:
        raise SystemExit(f"Nenhum par RGB/profundidade em {traj} "
                         f"(imagens: {len(images)}; esperado depth_left/<id>_left_depth.npy).")
    if missing:
        print(f"aviso: {missing} imagens sem profundidade correspondente foram ignoradas")
    return items


def load_depth(path: str | Path) -> np.ndarray:
    """npy -> float32 HxW em metros; NaN = inválido (<= 0 ou NaN); infinito e céu viram FAR_FINITE."""
    d = np.load(path)
    d = np.squeeze(d).astype(np.float32)
    if d.ndim != 2:
        raise ValueError(f"{path}: esperado array 2D, veio {d.shape}")
    d[~(d > 0)] = np.nan                       # 0, negativos e NaN: sem medida
    d[np.isposinf(d)] = FAR_FINITE
    return np.minimum(d, FAR_FINITE)


def make_loader(max_width: int | None = None, hfov_deg: float = HFOV_DEG):
    def loader(item) -> dict:
        _, rgb_path, depth_path = item
        bgr = cv2.imread(str(rgb_path))
        if bgr is None:
            raise ValueError(f"Não consegui ler a imagem {rgb_path}")
        gt = load_depth(depth_path)
        if gt.shape != bgr.shape[:2]:
            gt = cv2.resize(gt, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        if max_width and bgr.shape[1] > max_width:
            s = max_width / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            gt = cv2.resize(gt, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        return {"bgr": bgr, "gt": gt, "hfov": hfov_deg, "name": rgb_path.stem.replace("_left", "")}
    return loader
