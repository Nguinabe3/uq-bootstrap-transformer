"""Evaluate a trained checkpoint: point metrics on the test split.

Usage:
    python test.py --config configs/synthetic.yaml --checkpoint runs/synthetic_best.pt
"""
from __future__ import annotations

import argparse
import json

import torch
import yaml
from torch.utils.data import DataLoader

from models import PatchTransformer
from metrics import mae, mse, rmse, mape, smape
from train import build_data
from utils import set_seed


def main(cfg: dict, ckpt: str):
    set_seed(cfg["seed"])
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    data = build_data(cfg)
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = PatchTransformer(
        lookback=cfg["lookback"], horizon=cfg["horizon"], n_channels=cfg["n_channels"],
        patch_len=cfg["patch_len"], stride=cfg["stride"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(state["model"])
    model.eval()

    import numpy as np
    preds, targets = [], []
    with torch.no_grad():
        for x, y in DataLoader(data["test"], batch_size=cfg["batch_size"]):
            preds.append(model(x.to(device)).cpu().numpy())
            targets.append(y.numpy())
    yhat, y = np.concatenate(preds), np.concatenate(targets)
    out = {
        "MAE": mae(y, yhat), "MSE": mse(y, yhat), "RMSE": rmse(y, yhat),
        "MAPE": mape(y, yhat), "SMAPE": smape(y, yhat),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, args.checkpoint)
