#!/usr/bin/env python3
"""Gera calibrators/<modelo>.json para MiDaS / Depth Anything (profundidade relativa -> metros).

Usa o split 'calibration' do NYU do projeto DepthEstimation (mesmo procedimento do
simulate.py/evaluate.py). Só precisa rodar uma vez por modelo.

    python calibrate.py --model midas --depth-project ../DepthEstimation
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["midas", "depth_anything"])
ap.add_argument("--depth-project", default=str(HERE.parent / "DepthEstimation"))
ap.add_argument("--samples", type=int, default=200)
args = ap.parse_args()

project = Path(args.depth_project).resolve()
os.chdir(project)            
sys.path.insert(0, str(project))

from depth_models import TORCH_NAMES                                    # noqa: E402
from src.data import create_dataloader, create_dataset                  # noqa: E402
from src.evaluation import fit_metric_calibrator                        # noqa: E402
from src.models import create_model, resolve_model_config               # noqa: E402
from src.utils import get_device, load_config, set_seed                 # noqa: E402

sys.path.insert(0, str(HERE))
config = load_config("configs/config.yaml")
set_seed(42)
device = get_device("auto")
mc = resolve_model_config(config, TORCH_NAMES[args.model])
mc["device"] = str(device)
model = create_model({"model": mc})

ds = create_dataset(config, split="calibration")
ds.indices = ds.indices[: args.samples]
calibrator = fit_metric_calibrator(model, create_dataloader(ds, config), device,
                                   max_samples=args.samples, seed=42)
out = HERE / "calibrators" / f"{args.model}.json"
out.parent.mkdir(exist_ok=True)
calibrator.save(out)
print(f"scale={calibrator.scale:.5g} shift={calibrator.shift:.5g} -> {out}")
