"""Fit CAB-B on a trained checkpoint and evaluate on the test split.

Usage:
    python bootstrap.py --config configs/synthetic.yaml \
        --checkpoint runs/synthetic_best.pt [--variant mbb|iid|stationary] \
        [--no-attention] [--no-conformal]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from bootstrap import CABBootstrap
from models import PatchTransformer
from metrics import evaluate_intervals
from train import build_data
from utils import set_seed


def run(cfg: dict, ckpt: str, variant: str, use_attention: bool, use_conformal: bool):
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
        model,
        n_boot=cfg["n_boot"],
        alpha=cfg["alpha"],
        variant=variant,
        use_attention=use_attention,
        device=device,
        seed=cfg["seed"],
    ).fit(mk("cal"), mk("conf"))

    if not use_conformal:
        cab.q_h = np.zeros_like(cab.q_h)  # ablation: raw bootstrap intervals

    result = cab.predict(mk("test"), return_trajectories=True)
    summary = evaluate_intervals(result, cfg["alpha"])
    tag = f"{variant}{'' if use_attention else '_noattn'}{'' if use_conformal else '_noconf'}"
    out_path = os.path.join(cfg["out_dir"], f"{cfg['run_name']}_cab_{tag}.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    np.savez_compressed(
        os.path.join(cfg["out_dir"], f"{cfg['run_name']}_cab_{tag}_arrays.npz"),
        point=result["point"], lower=result["lower"], upper=result["upper"],
        target=result["target"], entropy=result["entropy"],
        trajectories=result["trajectories"][:64],  # cap file size
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--variant", default="mbb", choices=["mbb", "iid", "stationary"])
    ap.add_argument("--no-attention", action="store_true")
    ap.add_argument("--no-conformal", action="store_true")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    run(cfg, args.checkpoint, args.variant, not args.no_attention, not args.no_conformal)
