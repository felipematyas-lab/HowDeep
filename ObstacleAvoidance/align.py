"""Diagnóstico: alinha a saída do modelo ao groundtruth, quadro a quadro.

Serve para separar duas causas de erro em metros:
  * a FORMA da profundidade está boa, mas a escala/deslocamento global está errado
    (o alinhamento por quadro derruba o erro);
  * o modelo realmente não carrega informação de escala/forma útil neste ambiente
    (mesmo alinhado o erro continua alto).

Não é um método de navegação, é só para análise.
"""

from __future__ import annotations

import numpy as np

MIN_PIXELS = 100
MAX_FIT_PIXELS = 20000     


def _subsample(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.arange(n) if n <= MAX_FIT_PIXELS else rng.choice(n, MAX_FIT_PIXELS, replace=False)


def fit_inverse_affine(rel: np.ndarray, gt: np.ndarray, mask: np.ndarray, seed: int = 0):
    """Mínimos quadrados de  1/gt ≈ s·rel + b  nos pixels de `mask`. Retorna (s, b) ou None."""
    r, g = rel[mask].astype(np.float64), gt[mask].astype(np.float64)
    if r.size < MIN_PIXELS:
        return None
    idx = _subsample(r.size, np.random.default_rng(seed))
    r, g = r[idx], g[idx]
    if np.ptp(r) < 1e-9:
        return None
    A = np.c_[r, np.ones_like(r)]
    (s, b), *_ = np.linalg.lstsq(A, 1.0 / g, rcond=None)
    return (float(s), float(b)) if s > 0 else None    


def apply_inverse_affine(rel: np.ndarray, s: float, b: float, max_depth: float = 10.0) -> np.ndarray:
    inv = np.maximum(s * rel.astype(np.float64) + b, 1.0 / max_depth)
    return (1.0 / inv).astype(np.float32)


def fit_scale(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray):
    """Fator único (mediana de gt/pred) para modelos que já saem em metros."""
    if mask.sum() < MIN_PIXELS:
        return None
    return float(np.median(gt[mask] / pred[mask]))


def _nan_row() -> dict:
    nan = float("nan")
    return dict(align_mode="", align_scale=nan, align_shift=nan, absrel_aligned=nan, delta1_aligned=nan)


def align_frame(pred: np.ndarray, rel: np.ndarray | None, gt: np.ndarray, mask: np.ndarray,
                max_depth: float = 10.0) -> dict:
    """Alinha e mede. rel = saída relativa (inverso da profundidade) ou None se o modelo já é métrico."""
    out = _nan_row()
    if rel is not None:
        fit = fit_inverse_affine(rel, gt, mask)
        if fit is None:
            return out
        s, b = fit
        aligned = apply_inverse_affine(rel, s, b, max_depth)
        out.update(align_mode="inverso_afim", align_scale=s, align_shift=b)
    else:
        s = fit_scale(pred, gt, mask)
        if s is None:
            return out
        aligned = pred * np.float32(s)
        out.update(align_mode="escala", align_scale=s)
    ratio = aligned[mask] / gt[mask]
    out["absrel_aligned"] = float(np.mean(np.abs(aligned[mask] - gt[mask]) / gt[mask]))
    out["delta1_aligned"] = float(np.mean(np.maximum(ratio, 1 / ratio) < 1.25))
    return out
