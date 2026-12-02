#!/usr/bin/env python3
"""Avalia o desvio de obstáculos no HAMMER (versão HuggingFace, só RGB + profundidade).

Faz o mesmo que eval_tum.py: roda o modelo no RGB e o MESMO controlador (avoid.py) na
profundidade de referência (sensor industrial), e compara as decisões. Gera vídeo
anotado, CSV por amostra, resumo em JSON e gráfico.

    python eval_hammer.py --data HAMMER --model depth_anything --out resultados

Diferenças em relação ao TUM:
  * As amostras do HAMMER são imagens soltas, não um vídeo contínuo. Por padrão o controlador
    é reiniciado a cada amostra (sem suavização temporal); use --sequential se as amostras
    consecutivas forem de fato quadros seguidos da mesma trajetória.
  * O campo de visão vem do meta.json de cada amostra (se existir), senão de --hfov-deg.
  * A unidade do depth.png é detectada (metros ou milímetros); confira a linha "unidade"
    impressa no início e force com --depth-unit 1 (m) ou 0.001 (mm) se estiver errada.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from eval_common import add_common_args, build_params, run_report
from hammer_data import detect_unit, find_instances, make_loader


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="pasta do HAMMER extraída (a que contém .index.txt)")
    ap.add_argument("--depth-unit", default="auto", help="auto, ou metros por unidade (1 = m, 0.001 = mm)")
    ap.add_argument("--depth-file", default="depth.png")
    ap.add_argument("--sequential", action="store_true",
                    help="mantém suavização/histerese entre amostras (só se forem quadros consecutivos)")
    add_common_args(ap, fps=2.0)
    args = ap.parse_args()

    params = build_params(args)
    data = Path(args.data)
    items = find_instances(data, args.depth_file)
    print(f"{len(items)} amostras em {data}")

    if args.depth_unit == "auto":
        unit, p99 = detect_unit(items)
        print(f"unidade: {unit} m/unidade (auto; p99 mediano da profundidade = {p99:.1f}). "
              f"{'Interpretado como MILÍMETROS.' if unit != 1.0 else 'Interpretado como METROS.'} "
              "Se estiver errado, use --depth-unit.")
    else:
        unit = float(args.depth_unit)
        print(f"unidade: {unit} m/unidade (forçada)")
    loader = make_loader(data, unit, args.max_width or None)

    first = loader(items[0])
    g = first["gt"]
    fin = g[np.isfinite(g) & (g > 0)]
    fov = f"{first['hfov']:.1f}" if first["hfov"] else f"{params.hfov_deg} (padrão, sem meta.json)"
    print(f"1ª amostra ({first['name']}): imagem {first['bgr'].shape[1]}x{first['bgr'].shape[0]}, "
          f"profundidade válida {100 * fin.size / g.size:.0f}% "
          f"(min/mediana/max = {fin.min():.2f}/{np.median(fin):.2f}/{min(fin.max(), 999):.2f} m), FOV = {fov}°")

    run_report(args, params, items, loader, run_name=data.name, truth_name="Sensor",
               truth_label="Sensor industrial (verdade)", xlabel="amostra (ordem do índice)",
               independent=not args.sequential, extra={"dataset": "HAMMER", "depth_unit_m": unit})


if __name__ == "__main__":
    main()
