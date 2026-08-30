"""Single-input inference: point forecast + calibrated interval + trajectories.

Usage:
    python inference.py --config configs/synthetic.yaml \
        --checkpoint runs/synthetic_best.pt --index 0
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from bootstrap import CABBootstrap
from models import PatchTransformer
from train import build_data
from utils import set_seed


def main(cfg: dict, ckpt: str, index: int):
    set_seed(cfg["seed"])
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    data = build_data(cfg)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = PatchTransformer(
        lookback=cfg["lookback"], horizon=cfg["horizon"], n_channels=cfg["n_channels"],
        patch_len=cfg["patch_len"], stride=cfg["stride"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(state["model"])

    mk = lambda k: DataLoader(data[k], batch_size=cfg["batch_size"])
    cab = CABBootstrap(
        model, n_boot=cfg["n_boot"], alpha=cfg["alpha"], device=device, seed=cfg["seed"]
    ).fit(mk("cal"), mk("conf"))

    single = DataLoader(Subset(data["test"], [index]), batch_size=1)
    result = cab.predict(single, return_trajectories=True)
    print(json.dumps({
        "entropy_score": float(result["entropy"][0]),
        "point_first_step": result["point"][0, 0].tolist(),
        "lower_first_step": result["lower"][0, 0].tolist(),
        "upper_first_step": result["upper"][0, 0].tolist(),
    }, indent=2))
    np.savez_compressed("inference_result.npz", **{k: v for k, v in result.items()})
    print("full arrays saved to inference_result.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--index", type=int, default=0)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, args.checkpoint, args.index)
