"""Train the patch transformer point forecaster.

Usage:
    python train.py --config configs/synthetic.yaml
    python train.py --config configs/etth1.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets import WindowDataset, load_csv_dataset, make_synthetic, chrono_splits
from datasets.loader import StandardScaler
from models import PatchTransformer
from utils import set_seed, EarlyStopping, count_params


def build_data(cfg: dict) -> dict:
    lb, hz = cfg["lookback"], cfg["horizon"]
    if cfg["dataset"] == "synthetic":
        raw = make_synthetic(cfg.get("n_steps", 6000), cfg["n_channels"], cfg["seed"])
        tr, va, te = chrono_splits(len(raw), 0.7, 0.1)
        scaler = StandardScaler().fit(raw[tr])
        data = scaler.transform(raw)
        train_region = data[tr]
        n_tr = len(train_region)
        conf_start = int(n_tr * 0.85)
        cal_start = int(n_tr * 0.70)
        return {
            "train": WindowDataset(train_region[:cal_start], lb, hz),
            "cal": WindowDataset(train_region[cal_start:conf_start], lb, hz),
            "conf": WindowDataset(train_region[conf_start:], lb, hz),
            "val": WindowDataset(data[va], lb, hz),
            "test": WindowDataset(data[te], lb, hz),
            "scaler": scaler,
        }
    return load_csv_dataset(cfg["data_path"], lb, hz)


def train(cfg: dict) -> str:
    set_seed(cfg["seed"])
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    data = build_data(cfg)

    loaders = {
        k: DataLoader(
            data[k],
            batch_size=cfg["batch_size"],
            shuffle=(k == "train"),
            drop_last=(k == "train"),
        )
        for k in ("train", "val")
    }

    model = PatchTransformer(
        lookback=cfg["lookback"],
        horizon=cfg["horizon"],
        n_channels=cfg["n_channels"],
        patch_len=cfg["patch_len"],
        stride=cfg["stride"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
    ).to(device)
    print(f"model parameters: {count_params(model):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    stopper = EarlyStopping(patience=cfg["patience"])
    ckpt_path = os.path.join(cfg["out_dir"], f"{cfg['run_name']}_best.pt")
    os.makedirs(cfg["out_dir"], exist_ok=True)

    history = []
    t0 = time.time()
    for epoch in range(cfg["epochs"]):
        model.train()
        tr_loss, nb = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item()
            nb += 1
        sched.step()

        model.eval()
        va_loss, nv = 0.0, 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                va_loss += torch.nn.functional.mse_loss(model(x.to(device)), y.to(device)).item()
                nv += 1
        tr_loss, va_loss = tr_loss / max(nb, 1), va_loss / max(nv, 1)
        history.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": va_loss})
        print(f"epoch {epoch:03d}  train {tr_loss:.4f}  val {va_loss:.4f}")

        if stopper.step(va_loss):
            torch.save({"model": model.state_dict(), "cfg": cfg}, ckpt_path)
        if stopper.should_stop:
            print(f"early stopping at epoch {epoch}")
            break

    runtime = time.time() - t0
    with open(os.path.join(cfg["out_dir"], f"{cfg['run_name']}_history.json"), "w") as f:
        json.dump({"history": history, "runtime_sec": runtime}, f, indent=2)
    print(f"best val MSE {stopper.best:.4f}  runtime {runtime:.1f}s  ckpt {ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    train(cfg)
