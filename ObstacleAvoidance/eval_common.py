"""Parte comum dos avaliadores por dataset (HAMMER, TartanAir): argumentos, execução e relatório."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2

from avoid import Params
from eval_tum import evaluate, make_frame, plot_timeseries


def add_common_args(ap, fps: float) -> None:
    ap.add_argument("--model", default="depth_anything", choices=["midas", "depth_anything"])
    ap.add_argument("--depth-project", default=str(Path(__file__).resolve().parent.parent / "DepthEstimation"))
    ap.add_argument("--out", default="resultados")
    ap.add_argument("--stride", type=int, default=1, help="usa 1 a cada N amostras/quadros")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-valid", type=float, default=0.7, help="fração mínima de pixels válidos na faixa")
    ap.add_argument("--range", type=float, nargs=2, default=(0.5, 4.0), metavar=("MIN", "MAX"),
                    help="faixa (m) usada em AbsRel/δ1/razão")
    ap.add_argument("--max-width", type=int, default=960, help="reduz imagens mais largas (0 = não reduz)")
    ap.add_argument("--fps", type=float, default=fps, help="fps do vídeo de saída")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--align", action="store_true",
                    help="diagnóstico oráculo: alinha o modelo à verdade quadro a quadro (escala/deslocamento) "
                         "para separar erro de calibração de erro de forma")
    for name, default in vars(Params()).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)


def build_params(args) -> Params:
    return Params(**{k: getattr(args, k) for k in vars(Params())})


def run_report(args, params: Params, items, loader, run_name: str, truth_name: str, truth_label: str,
               xlabel: str, independent: bool, extra: dict | None = None) -> dict:
    """Roda modelo + controlador em todos os itens e grava vídeo, CSV, resumo e gráfico."""
    from depth_models import load_model
    from run import draw

    model = load_model(args.model, args.depth_project)
    out = Path(args.out) / f"{run_name}_{args.model}"
    out.mkdir(parents=True, exist_ok=True)

    writer, size = None, None
    def on_frame(bgr, pred, gt, valid, cm, cg, row):
        nonlocal writer, size
        if args.no_video:
            return
        frame = make_frame(draw, params, bgr, pred, gt, valid, cm, cg, row, truth_name=truth_name)
        if writer is None:                     
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(str(out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, size)
        if (frame.shape[1], frame.shape[0]) != size:
            frame = cv2.resize(frame, size)
        writer.write(frame)

    rows, summary = evaluate(items, model, params, args.min_valid, args.stride, args.max_frames,
                             on_frame, loader=loader, independent=independent,
                             reliable_range=tuple(args.range), align=args.align)
    if writer:
        writer.release()
    if not rows:
        raise SystemExit("Nenhuma amostra processada.")

    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hf = [r["hfov_deg"] for r in rows]
    summary.update({"model": args.model, "independent_samples": independent,
                    "hfov_deg_min_max": [min(hf), max(hf)],
                    "params": {k: v for k, v in vars(params).items() if k != "hfov_deg"}})
    if args.align and hasattr(model, "scale"):
        summary["calibrator"] = {"scale": model.scale, "shift": model.shift}
    summary.update(extra or {})
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_timeseries(rows, params, out / "front_distance.png", xlabel=xlabel,
                    truth_label=truth_label, independent=independent)

    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in summary.items() if k not in ("definitions", "params")},
                     indent=2, ensure_ascii=False))
    print(f"Saídas em {out}/  (video.mp4, frames.csv, summary.json, front_distance.png)")
    return summary
