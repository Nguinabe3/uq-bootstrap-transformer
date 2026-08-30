"""Demo-study baselines on the same trained checkpoint:
MC dropout intervals and Gaussian residual intervals.

Usage:
    python scripts/run_baselines.py --config configs/synthetic.yaml \
        --checkpoint runs/synthetic_best.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from models import PatchTransformer
from metrics import evaluate_intervals, crps_ensemble
from train import build_data
from utils import set_seed


def load_model(cfg, ckpt):
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = PatchTransformer(
        lookback=cfg["lookback"], horizon=cfg["horizon"], n_channels=cfg["n_channels"],
        patch_len=cfg["patch_len"], stride=cfg["stride"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(state["model"])
    return model


@torch.no_grad()
def mc_dropout(model, loader, n_samples: int, alpha: float):
    model.train()  # activate dropout; RevIN stats still per-window
    preds, targets = [], []
    for x, y in loader:
        samples = torch.stack([model(x) for _ in range(n_samples)])  # (S, B, H, C)
        preds.append(samples.numpy())
        targets.append(y.numpy())
    traj = np.concatenate(preds, axis=1).transpose(1, 0, 2, 3)  # (n, S, H, C)
    y = np.concatenate(targets)
    point = traj.mean(axis=1)
    lo = np.quantile(traj, alpha / 2, axis=1)
    hi = np.quantile(traj, 1 - alpha / 2, axis=1)
    return {"point": point, "lower": lo, "upper": hi, "target": y, "trajectories": traj}


@torch.no_grad()
def gaussian_residual(model, cal_loader, test_loader, alpha: float):
    """Homoscedastic Gaussian intervals from calibration residual std."""
    model.eval()
    def collect(loader):
        p, t = [], []
        for x, y in loader:
            p.append(model(x).numpy()); t.append(y.numpy())
        return np.concatenate(p), np.concatenate(t)
    cp, ct = collect(cal_loader)
    sigma = (ct - cp).std(axis=0, ddof=1)  # (H, C)
    from math import sqrt
    import statistics
    z = statistics.NormalDist().inv_cdf(1 - alpha / 2)
    tp, tt = collect(test_loader)
    return {"point": tp, "lower": tp - z * sigma, "upper": tp + z * sigma, "target": tt}


def main(cfg, ckpt, which: str, n_samples: int):
    set_seed(cfg["seed"])
    data = build_data(cfg)
    mk = lambda k: DataLoader(data[k], batch_size=cfg["batch_size"])
    model = load_model(cfg, ckpt)
    results = {}

    if which in ("all", "mc"):
        r = mc_dropout(model, mk("test"), n_samples=n_samples, alpha=cfg["alpha"])
        results["mc_dropout"] = evaluate_intervals(r, cfg["alpha"])
    if which in ("all", "gauss"):
        r = gaussian_residual(model, mk("cal"), mk("test"), cfg["alpha"])
        results["gaussian_residual"] = evaluate_intervals(r, cfg["alpha"])

    out = os.path.join(cfg["out_dir"], f"{cfg['run_name']}_baselines_{which}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--which", default="all", choices=["all", "mc", "gauss"])
    ap.add_argument("--samples", type=int, default=50)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, args.checkpoint, args.which, args.samples)
