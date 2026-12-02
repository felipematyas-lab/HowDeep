#!/usr/bin/env python3
"""Avalia o desvio de obstáculos numa sequência do TUM RGB-D.

Para cada quadro: roda o modelo no RGB e o MESMO controlador (avoid.py) na profundidade
do Kinect, e compara as decisões. Gera vídeo anotado, CSV por quadro,
resumo em JSON e um gráfico da distância à frente ao longo do tempo.

    python eval_tum.py --seq rgbd_dataset_freiburg2_pioneer_slam --model depth_anything --out resultados

Formato esperado da sequência (pasta extraída do .tgz do TUM):
    rgb.txt, depth.txt, rgb/*.png, depth/*.png (16 bits, 5000 = 1 m, 0 = sem medida)

Atenção: o ground truth é a profundidade do Kinect, não um rótulo de obstáculo. Ela tem buracos
(vidro, superfícies brilhantes, perto demais ou longe demais). Quadros em que a faixa usada
tem muitos buracos são EXCLUÍDOS das métricas (--min-valid) e contados no resumo.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from align import align_frame
from avoid import Avoider, Params

DEPTH_SCALE = 5000.0        # TUM: valor 5000 = 1 m
KINECT_HFOV_DEG = 62.7      # 2*atan(320/525): fx=525 px em 640 px de largura (calibração padrão do Kinect)
GT_RELIABLE = (0.5, 4.0)    # faixa (m) em que o Kinect é confiável, usada nas métricas de profundidade


def read_list(path: Path) -> list[tuple[float, str]]:
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            t, name = line.split()[:2]
            out.append((float(t), name))
    return out


def associate(seq: Path, max_dt: float = 0.02) -> list[tuple[float, Path, Path]]:
    """Casa cada RGB com a profundidade de timestamp mais próximo (|dt| <= max_dt s)."""
    rgb, depth = read_list(seq / "rgb.txt"), read_list(seq / "depth.txt")
    if not rgb or not depth:
        raise SystemExit(f"rgb.txt/depth.txt vazios ou ausentes em {seq}")
    dt = np.array([t for t, _ in depth])
    pairs = []
    for t, name in rgb:
        i = int(np.searchsorted(dt, t))
        cand = [j for j in (i - 1, i) if 0 <= j < len(dt)]
        j = min(cand, key=lambda k: abs(dt[k] - t))
        if abs(dt[j] - t) <= max_dt:
            pairs.append((t, seq / name, seq / depth[j][1]))
    return pairs


def read_depth(path: Path) -> np.ndarray:
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None or d.dtype != np.uint16:
        raise ValueError(f"Profundidade inválida (esperado PNG 16 bits): {path}")
    d = d.astype(np.float32) / DEPTH_SCALE
    d[d <= 0] = np.nan                      # 0 = sem medida no TUM
    return d


def tum_loader(item) -> dict:
    """Carrega um item (t, rgb_path, depth_path). Outros datasets trocam só esta função."""
    _, rgb_path, depth_path = item
    return {"bgr": cv2.imread(str(rgb_path)), "gt": read_depth(depth_path),
            "hfov": None, "name": Path(rgb_path).name}


def evaluate(pairs, model, params: Params, min_valid: float = 0.7, stride: int = 1,
             max_frames: int | None = None, on_frame=None, loader=None,
             independent: bool = False, reliable_range=GT_RELIABLE, align: bool = False):
    """Percorre os itens, devolve (linhas por quadro, resumo).

    loader(item) -> {"bgr", "gt" (m, NaN = sem medida), "hfov" (graus ou None), "name"}.
    independent=True reinicia a suavização/histerese a cada item (para imagens sem
    continuidade temporal, como as de um benchmark de imagens soltas).
    align=True acrescenta o diagnóstico "oráculo" (align.py): alinha a saída do modelo à verdade
    quadro a quadro e registra escala/deslocamento ajustados e o erro depois do alinhamento.
    """
    loader = loader or tum_loader
    av_model, av_gt = Avoider(params), Avoider(params)   # estados de suavização independentes
    rows = []
    for n, item in enumerate(pairs[::stride]):
        if max_frames and n >= max_frames:
            break
        t = item[0]
        loaded = loader(item)
        bgr, gt = loaded["bgr"], loaded["gt"]
        if loaded.get("hfov"):
            params.hfov_deg = float(loaded["hfov"])      # campo de visão próprio desta imagem
        if independent:
            av_model.reset(); av_gt.reset()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        rel = None
        if align and hasattr(model, "predict_relative"):      # MiDaS / Depth Anything: guarda a saída bruta
            rel = model.predict_relative(rgb)
            pred = model.to_depth(rel)
        else:
            pred = model.predict(rgb)
        ms = 1000 * (time.perf_counter() - t0)

        valid = np.isfinite(gt) & (gt > 0)
        h = gt.shape[0]
        y0, y1 = int(h * params.band_top), max(int(h * params.band_bottom), int(h * params.band_top) + 1)
        valid_frac = float(valid[y0:y1].mean())
        gt_ok = valid_frac >= min_valid
        gt_filled = np.where(valid, np.minimum(gt, params.max_range), params.max_range)

        cm, cg = av_model.step(pred), av_gt.step(gt_filled)

        reliable = valid & (gt >= reliable_range[0]) & (gt <= reliable_range[1])
        if reliable.sum() > 100:
            ratio = pred[reliable] / gt[reliable]
            absrel = float(np.mean(np.abs(pred[reliable] - gt[reliable]) / gt[reliable]))
            delta1 = float(np.mean(np.maximum(ratio, 1 / ratio) < 1.25))
            med_ratio = float(np.median(ratio))
        else:
            absrel = delta1 = med_ratio = float("nan")

        gt_blocked = cg.front_dist < params.clear_dist
        mdl_blocked = cm.front_dist < params.clear_dist
        if not gt_ok:
            status = "GT_INVALIDO"
        elif gt_blocked and not mdl_blocked:
            status = "PERDEU_OBSTACULO"
        elif mdl_blocked and not gt_blocked:
            status = "ALARME_FALSO"
        else:
            status = "OK"
        row = dict(
            frame=n * stride, t=t, name=loaded.get("name", ""), hfov_deg=round(params.hfov_deg, 1), gt_ok=gt_ok, valid_frac=round(valid_frac, 3), status=status,
            gt_action=cg.action, gt_front=round(cg.front_dist, 3), gt_v=round(cg.v, 3), gt_w=round(cg.w, 3),
            mdl_action=cm.action, mdl_front=round(cm.front_dist, 3), mdl_v=round(cm.v, 3), mdl_w=round(cm.w, 3),
            absrel=absrel, delta1=delta1, median_ratio=med_ratio, model_ms=round(ms, 1),
            gt_critical=bool(cg.front_dist < params.stop_dist),
        )
        n_sec = params.n_sectors
        edges = np.linspace(0, gt.shape[1], n_sec + 1).astype(int)
        for i in range(n_sec):                  # o que o controlador viu em cada setor (suavizado, como na decisão)
            row[f"gt_s{i}"] = round(float(cg.sector_dist[i]), 3)
        for i in range(n_sec):
            row[f"mdl_s{i}"] = round(float(cm.sector_dist[i]), 3)
        for i in range(n_sec):                  # fração de pixels com medida do sensor dentro da faixa, por setor
            row[f"gt_valid_s{i}"] = round(float(valid[y0:y1, edges[i]:edges[i + 1]].mean()), 3)
        row["gt_target_sector"] = -1 if cg.target_sector is None else int(cg.target_sector)
        row["mdl_target_sector"] = -1 if cm.target_sector is None else int(cm.target_sector)
        if align:
            row.update({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in align_frame(pred, rel, gt, reliable, params.max_range).items()})
        rows.append(row)
        if on_frame:
            on_frame(bgr, pred, gt, valid, cm, cg, row)
    return rows, summarize(rows, params)


def summarize(rows, params: Params) -> dict:
    used = [r for r in rows if r["gt_ok"]]
    s = {"frames_total": len(rows), "frames_used": len(used),
         "frames_excluded_gt_invalid": len(rows) - len(used)}
    if not used:
        return s
    gt_blocked = [r for r in used if r["gt_front"] < params.clear_dist]
    gt_free = [r for r in used if r["gt_front"] >= params.clear_dist]
    critical = [r for r in used if r["gt_critical"]]
    both_turn = [r for r in used if _g(r, "gt") != "FORWARD" and _g(r, "mdl") != "FORWARD"
                 and r["gt_w"] != 0 and r["mdl_w"] != 0]
    def mean(key):
        v = [r[key] for r in used if not np.isnan(r[key])]
        return float(np.mean(v)) if v else float("nan")
    s.update({
        "same_action_group_pct": 100 * float(np.mean([_g(r, "gt") == _g(r, "mdl") for r in used])),
        "same_turn_direction_pct": (100 * float(np.mean([np.sign(r["gt_w"]) == np.sign(r["mdl_w"]) for r in both_turn]))
                                    if both_turn else None),
        "gt_blocked_frames": len(gt_blocked),
        "missed_obstacle_pct": (100 * float(np.mean([r["mdl_front"] >= params.clear_dist for r in gt_blocked]))
                                if gt_blocked else None),
        "gt_critical_frames": len(critical),
        "missed_critical_pct": (100 * float(np.mean([r["mdl_front"] >= params.stop_dist for r in critical]))
                                if critical else None),
        "false_alarm_pct": (100 * float(np.mean([r["mdl_front"] < params.clear_dist for r in gt_free]))
                            if gt_free else None),
        "mean_abs_front_error_m": float(np.mean([abs(r["mdl_front"] - r["gt_front"]) for r in used])),
        "mean_abs_v_diff_mps": float(np.mean([abs(r["mdl_v"] - r["gt_v"]) for r in used])),
        "absrel_0.5_4m": mean("absrel"),
        "delta1_0.5_4m": mean("delta1"),
        "median_pred_over_gt": mean("median_ratio"),
        "model_ms_mean": float(np.mean([r["model_ms"] for r in rows])),
        **_align_summary(used),
        "definitions": {
            "missed_obstacle": f"verdade com espaço livre à frente < {params.clear_dist} m e modelo >= {params.clear_dist} m",
            "missed_critical": f"verdade com espaço livre à frente < {params.stop_dist} m e modelo >= {params.stop_dist} m (modelo não pararia)",
            "false_alarm": f"verdade livre (>= {params.clear_dist} m) e modelo com obstáculo (< {params.clear_dist} m)",
            "median_pred_over_gt": "< 1 = modelo subestima a distância; > 1 = superestima",
        },
    })
    return s


def _align_summary(used) -> dict:
    if not used or "absrel_aligned" not in used[0]:
        return {}
    def col(key):
        v = np.array([r[key] for r in used], dtype=float)
        return v[np.isfinite(v)]
    out = {"align_mode": next((r["align_mode"] for r in used if r["align_mode"]), None)}
    for key, name in (("absrel_aligned", "absrel_aligned"), ("delta1_aligned", "delta1_aligned")):
        v = col(key)
        out[name] = float(np.mean(v)) if v.size else None
    for key in ("align_scale", "align_shift"):
        v = col(key)
        out[key] = ({"p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
                     "p90": float(np.percentile(v, 90))} if v.size else None)
    return out


def _g(r, who):
    v, w = r[f"{who}_v"], r[f"{who}_w"]
    return "STOP" if v == 0 else "FORWARD" if abs(w) < 0.1 else "TURN"


STATUS_COLOR = {"OK": (80, 160, 60), "PERDEU_OBSTACULO": (50, 50, 220),
                "ALARME_FALSO": (0, 150, 230), "GT_INVALIDO": (120, 120, 120)}
STATUS_TEXT = {"OK": "OK: modelo e sensor concordam", "PERDEU_OBSTACULO": "PERDEU OBSTACULO: sensor ve obstaculo, modelo nao",
               "ALARME_FALSO": "ALARME FALSO: modelo ve obstaculo, sensor nao", "GT_INVALIDO": "sensor sem dados suficientes (frame excluido)"}


def depth_color(depth: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    depth = np.nan_to_num(depth, nan=0.0, posinf=10.0)
    img = cv2.applyColorMap((255 - np.clip(depth / 5.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    if valid is not None:
        img[~valid] = 0
    return img


def label(img, text, org=(8, 22)):
    from run import put_text
    put_text(img, text, org, scale=0.55)


def make_frame(draw, params, bgr, pred, gt, valid, cm, cg, row, scale=0.75, truth_name="Kinect"):
    """[RGB + decisão do modelo | profundidade do modelo | profundidade do Kinect] + faixa de status."""
    left_right = draw(bgr, pred, cm, params)                 # já vem [overlay | mapa do modelo]
    w = bgr.shape[1]
    from run import draw_sectors
    gt_img = depth_color(gt, valid)
    draw_sectors(gt_img, cg.sector_dist, params, cg.target_sector)   # mesma faixa e setores do modelo
    label(gt_img, f"{truth_name} (verdade) frente={cg.front_dist:.2f} m  {cg.action}")
    label(left_right[:, w:], f"Modelo frente={cm.front_dist:.2f} m")
    panel = np.hstack([left_right, gt_img])
    bar = np.full((34, panel.shape[1], 3), STATUS_COLOR[row["status"]], np.uint8)
    head = f"t={row['t']:.2f}s" if truth_name == "Kinect" else str(row.get("name", ""))[-40:]
    label(bar, f"{head}  {STATUS_TEXT[row['status']]}", (10, 23))
    out = np.vstack([bar, panel])
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def plot_timeseries(rows, params: Params, path: Path, xlabel: str = "tempo (s)",
                    truth_label: str = "Kinect (verdade)", independent: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE = "#2a78d6", "#eb6834"      # validados (CVD/contraste) com validate_palette.js
    INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
    t = np.array([r["t"] for r in rows]) - rows[0]["t"]
    gt = np.array([r["gt_front"] for r in rows])
    md = np.array([r["mdl_front"] for r in rows])
    ok = np.array([r["gt_ok"] for r in rows])
    miss = np.array([r["status"] == "PERDEU_OBSTACULO" for r in rows])

    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
    if independent:      # amostras sem continuidade: só pontos (linhas sugeririam um vídeo que não existe)
        ax.plot(t, np.where(ok, gt, np.nan), ls="none", marker="D", ms=4, mfc="none", mec=ORANGE, mew=1.2,
                label=truth_label)
        ax.plot(t, md, ls="none", marker="o", ms=3.5, color=BLUE, label="Modelo")
    else:
        ax.plot(t, np.where(ok, gt, np.nan), color=ORANGE, lw=1.8, ls="--", label=truth_label)
        ax.plot(t, md, color=BLUE, lw=1.8, label="Modelo")
    ax.axhline(params.clear_dist, color=MUTED, lw=0.8, ls=":")
    ax.axhline(params.stop_dist, color=MUTED, lw=0.8, ls=":")
    ax.text(t[-1], params.clear_dist, "  obstáculo (clear_dist)", va="center", fontsize=8, color=MUTED)
    ax.text(t[-1], params.stop_dist, "  parar (stop_dist)", va="center", fontsize=8, color=MUTED)
    if miss.any():                       # marca os instantes em que o modelo perdeu um obstáculo
        ax.scatter(t[miss], np.full(miss.sum(), 0.2), marker="|", s=70, color=INK,
                   label="modelo perdeu obstáculo")
    ax.set_ylim(0, 6); ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(xlabel, color=MUTED); ax.set_ylabel("espaço livre à frente (m)", color=MUTED)
    ax.set_title("Distância livre à frente: modelo × sensor", loc="left", color=INK, fontsize=12)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True, help="pasta da sequência TUM extraída")
    ap.add_argument("--model", default="depth_anything", choices=["midas", "depth_anything"])
    ap.add_argument("--depth-project", default=str(Path(__file__).resolve().parent.parent / "DepthEstimation"))
    ap.add_argument("--out", default="resultados")
    ap.add_argument("--stride", type=int, default=2, help="usa 1 a cada N quadros (30 Hz / N)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-valid", type=float, default=0.7, help="fração mínima de pixels válidos do Kinect na faixa")
    ap.add_argument("--max-dt", type=float, default=0.02, help="diferença máxima de timestamp RGB-profundidade (s)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--align", action="store_true",
                    help="diagnóstico oráculo: alinha o modelo à verdade quadro a quadro (ver align.py)")
    defaults = Params(hfov_deg=KINECT_HFOV_DEG)
    for name, default in vars(defaults).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    args = ap.parse_args()

    from depth_models import load_model
    from run import draw

    params = Params(**{k: getattr(args, k) for k in vars(defaults)})
    seq = Path(args.seq)
    pairs = associate(seq, args.max_dt)
    print(f"{len(pairs)} pares RGB-profundidade em {seq.name}")
    model = load_model(args.model, args.depth_project)
    out = Path(args.out) / f"{seq.name}_{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    writer = None
    def on_frame(bgr, pred, gt, valid, cm, cg, row):
        nonlocal writer
        if args.no_video:
            return
        frame = make_frame(draw, params, bgr, pred, gt, valid, cm, cg, row)
        if writer is None:
            writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     30 / args.stride, (frame.shape[1], frame.shape[0]))
        writer.write(frame)

    rows, summary = evaluate(pairs, model, params, args.min_valid, args.stride, args.max_frames, on_frame,
                             align=args.align)
    if writer:
        writer.release()
    if not rows:
        raise SystemExit("Nenhum quadro processado.")

    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary["params"] = vars(params)
    summary["model"] = args.model
    if args.align and hasattr(model, "scale"):
        summary["calibrator"] = {"scale": model.scale, "shift": model.shift}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_timeseries(rows, params, out / "front_distance.png")

    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in summary.items() if k not in ("definitions", "params")}, indent=2, ensure_ascii=False))
    print(f"Saídas em {out}/  (video.mp4, frames.csv, summary.json, front_distance.png)")


if __name__ == "__main__":
    main()
