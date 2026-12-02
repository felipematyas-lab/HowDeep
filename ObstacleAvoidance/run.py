#!/usr/bin/env python3
"""Vídeo/imagens -> modelo de profundidade -> comando de desvio.

Exemplos:
    python run.py --source video.mp4 --save out.mp4
    python run.py --source fotos/ --no-gui --save-frames saida/
    python run.py --source 0 --model depth_anything --depth-project ../DepthEstimation

Teclas na janela: q / ESC = sair.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from avoid import Avoider, Params
from depth_models import load_model

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
COLORS = {"red": (60, 60, 230), "yellow": (40, 200, 240), "green": (80, 200, 80)}


def frames(source: str):
    """Gera frames BGR de webcam (índice), vídeo, imagem ou pasta de imagens."""
    if source.isdigit() or Path(source).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        if not cap.isOpened():
            raise SystemExit(f"Não consegui abrir a fonte: {source}")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()
        return
    path = Path(source)
    files = sorted(f for f in path.iterdir() if f.suffix.lower() in IMG_EXT) if path.is_dir() else [path]
    if not files:
        raise SystemExit(f"Nenhuma imagem em {source}")
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            yield img


def send_command(v: float, w: float) -> None:
    """PONTO DE INTEGRAÇÃO COM O ROBÔ: troque este corpo pelo seu envio
    (serial, ROS /cmd_vel, socket, ...). v em m/s, w em rad/s (+ = esquerda)."""
    pass


def put_text(img, text, org=(8, 24), scale=0.6):
    """Texto branco sobre tarja escura (legível em qualquer fundo)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 2), (25, 25, 25), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_sectors(img: np.ndarray, sector_dist, params: Params, target: int | None = None) -> None:
    """Desenha NO LUGAR a faixa (ROI) e, logo abaixo, uma caixa por setor com a distância (m).

    Vermelho < stop_dist, amarelo < clear_dist, verde acima; contorno branco = setor-alvo.
    Os mesmos valores que o controlador usou, então serve igual para o modelo e para o sensor.
    """
    h, w = img.shape[:2]
    y0, y1 = int(h * params.band_top), max(int(h * params.band_bottom), int(h * params.band_top) + 1)
    cv2.rectangle(img, (0, y0), (w - 1, y1), (255, 255, 255), 1)
    edges = np.linspace(0, w, params.n_sectors + 1).astype(int)
    for i in range(1, params.n_sectors):                       # divisórias dos setores dentro da faixa
        cv2.line(img, (edges[i], y0), (edges[i], y1), (255, 255, 255), 1)
    for i, dist in enumerate(sector_dist):
        color = COLORS["red"] if dist < params.stop_dist else \
                COLORS["yellow"] if dist < params.clear_dist else COLORS["green"]
        cv2.rectangle(img, (edges[i], y1 + 4), (edges[i + 1] - 2, y1 + 24), color, -1)
        cv2.putText(img, f"{dist:.1f}", (edges[i] + 4, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        if i == target:
            cv2.rectangle(img, (edges[i], y1 + 4), (edges[i + 1] - 2, y1 + 24), (255, 255, 255), 2)


def draw(bgr: np.ndarray, depth: np.ndarray, cmd, params: Params) -> np.ndarray:
    h, w = bgr.shape[:2]
    out = bgr.copy()
    draw_sectors(out, cmd.sector_dist, params, cmd.target_sector)
    # seta de direção
    base = (w // 2, h - 30)
    tip = (int(base[0] - 120 * np.sin(cmd.w)), int(base[1] - 60 * (cmd.v / params.v_max) - 10))
    cv2.arrowedLine(out, base, tip, (255, 120, 0), 4, tipLength=0.3)
    put_text(out, f"{cmd.action}  v={cmd.v:.2f} w={cmd.w:+.2f}  frente={cmd.front_dist:.2f}m")
    # profundidade colorida (perto = quente), escala fixa 0-5 m, com a mesma faixa e os mesmos setores
    dvis = cv2.applyColorMap((255 - np.clip(depth / 5.0, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    draw_sectors(dvis, cmd.sector_dist, params, cmd.target_sector)
    return np.hstack([out, dvis])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="índice da webcam, vídeo, imagem ou pasta")
    ap.add_argument("--model", default="fastdepth", choices=["fastdepth", "midas", "depth_anything"])
    ap.add_argument("--depth-project", default=str(Path(__file__).resolve().parent.parent / "DepthEstimation"))
    ap.add_argument("--no-gui", action="store_true", help="não abrir janela")
    ap.add_argument("--save", help="grava um vídeo com a visualização (ex.: out.mp4)")
    ap.add_argument("--save-frames", help="pasta para salvar um PNG por frame")
    ap.add_argument("--max-width", type=int, default=640, help="reduz frames largos (velocidade)")
    for name, default in vars(Params()).items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default)
    args = ap.parse_args()

    params = Params(**{k: getattr(args, k) for k in vars(Params())})
    model = load_model(args.model, args.depth_project)
    avoider = Avoider(params)
    writer = None
    if args.save_frames:
        Path(args.save_frames).mkdir(parents=True, exist_ok=True)

    gui = not args.no_gui
    for n, bgr in enumerate(frames(args.source)):
        if bgr.shape[1] > args.max_width:
            s = args.max_width / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        t0 = time.perf_counter()
        depth = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        t1 = time.perf_counter()
        cmd = avoider.step(depth)
        send_command(cmd.v, cmd.w)
        print(f"frame {n:04d} | {cmd.action:<10} v={cmd.v:.2f} w={cmd.w:+.2f} | "
              f"frente={cmd.front_dist:.2f}m | setores={" ".join(f"{x:.1f}" for x in cmd.sector_dist)} | "
              f"modelo {1000 * (t1 - t0):.0f} ms")

        if gui or args.save or args.save_frames:
            vis = draw(bgr, depth, cmd, params)
            if args.save_frames:
                cv2.imwrite(str(Path(args.save_frames) / f"frame_{n:04d}.png"), vis)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                             (vis.shape[1], vis.shape[0]))
                writer.write(vis)
            if gui:
                try:
                    cv2.imshow("desvio de obstaculos (q = sair)", vis)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                except cv2.error:
                    print("(sem suporte a janela neste OpenCV; use --no-gui)")
                    gui = False

    send_command(0.0, 0.0)
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
