#!/usr/bin/env python3
"""Avalia o desvio de obstáculos numa trajetória do TartanAir (RGB esquerdo + profundidade do simulador).

Faz o mesmo que eval_tum.py / eval_hammer.py: roda o modelo no RGB e o MESMO controlador (avoid.py)
na profundidade de referência, e compara as decisões.

    python eval_tartanair.py --seq tartanair/abandonedfactory/Easy/P000 --model depth_anything --out resultados

Atenção:
  * A verdade vem do simulador: sem ruído de sensor, mas as imagens são SINTÉTICAS (Unreal Engine),
    então o modelo pode ir pior do que em imagens reais. Use para validar a lógica e a comparação
    entre modelos, não como medida da precisão no mundo real.
  * Os quadros são consecutivos: a suavização do controlador fica ligada (--independent desliga).
  * A câmera do TartanAir tem FOV de 90 graus e a trajetória pode inclinar/subir (não é um robô
    de solo): se o chão ou o teto aparecer na faixa de linhas, ajuste --band-top/--band-bottom.
  * Os arquivos esperados são os do tartanair_tools (image_left/*.png, depth_left/*.npy).
"""

from __future__ import annotations

import argparse

import numpy as np

from eval_common import add_common_args, build_params, run_report
from tartanair_data import HFOV_DEG, find_frames, find_trajectory, make_loader


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True, help="pasta da trajetória (ex.: .../abandonedfactory/Easy/P000)")
    ap.add_argument("--fov", type=float, default=HFOV_DEG, help="FOV horizontal da câmera em graus (oficial: 90)")
    ap.add_argument("--independent", action="store_true", help="reinicia o controlador a cada quadro")
    add_common_args(ap, fps=10.0)
    args = ap.parse_args()

    params = build_params(args)
    traj = find_trajectory(args.seq)
    items = find_frames(traj)
    print(f"{len(items)} quadros em {traj}")
    loader = make_loader(args.max_width or None, args.fov)

    first = loader(items[0])
    g = first["gt"]
    fin = g[np.isfinite(g) & (g > 0)]
    print(f"1º quadro ({first['name']}): imagem {first['bgr'].shape[1]}x{first['bgr'].shape[0]}, "
          f"profundidade válida {100 * fin.size / g.size:.0f}% "
          f"(min/mediana/max = {fin.min():.2f}/{np.median(fin):.2f}/{min(fin.max(), 999):.2f} m), FOV = {args.fov}°")

    parts = [traj.parent.parent.name, traj.parent.name, traj.name]
    run_report(args, params, items, loader, run_name="tartanair_" + "_".join(parts),
               truth_name="Simulador", truth_label="Simulador (verdade)", xlabel="quadro",
               independent=args.independent, extra={"dataset": "TartanAir", "trajectory": str(traj)})


if __name__ == "__main__":
    main()
