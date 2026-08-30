"""Budget-aware resumable trainer for constrained environments.

Runs training for at most --budget seconds, checkpoints full state
(model, optimizer, scheduler, epoch, early-stop state), and exits.
Invoke repeatedly until it prints FINISHED. Produces the same
`<run>_best.pt` as train.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from torch.utils.data import DataLoader

from models import PatchTransformer
from train import build_data
from utils import set_seed, EarlyStopping


def main(cfg, budget: float):
    set_seed(cfg["seed"])
    device = "cpu"
    data = build_data(cfg)
    tr = DataLoader(data["train"], batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    va = DataLoader(data["val"], batch_size=cfg["batch_size"])

    model = PatchTransformer(
        lookback=cfg["lookback"], horizon=cfg["horizon"], n_channels=cfg["n_channels"],
        patch_len=cfg["patch_len"], stride=cfg["stride"], d_model=cfg["d_model"],
        n_heads=cfg["n_heads"], n_layers=cfg["n_layers"], d_ff=cfg["d_ff"],
        dropout=cfg["dropout"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    stopper = EarlyStopping(patience=cfg["patience"])

    os.makedirs(cfg["out_dir"], exist_ok=True)
    state_path = os.path.join(cfg["out_dir"], f"{cfg['run_name']}_state.pt")
    best_path = os.path.join(cfg["out_dir"], f"{cfg['run_name']}_best.pt")
    hist_path = os.path.join(cfg["out_dir"], f"{cfg['run_name']}_history.json")

    epoch0, history, elapsed_prev = 0, [], 0.0
    if os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); epoch0 = st["epoch"] + 1
        stopper.best, stopper.counter = st["best"], st["counter"]
        history, elapsed_prev = st["history"], st.get("elapsed", 0.0)

    t0 = time.time()
    for epoch in range(epoch0, cfg["epochs"]):
        model.train()
        tr_loss, nb = 0.0, 0
        for x, y in tr:
            opt.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += loss.item(); nb += 1
        sched.step()
        model.eval()
        va_loss, nv = 0.0, 0
        with torch.no_grad():
            for x, y in va:
                va_loss += torch.nn.functional.mse_loss(model(x), y).item(); nv += 1
        tr_loss, va_loss = tr_loss / max(nb, 1), va_loss / max(nv, 1)
        history.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": va_loss})
        print(f"epoch {epoch:03d}  train {tr_loss:.4f}  val {va_loss:.4f}", flush=True)
        if stopper.step(va_loss):
            torch.save({"model": model.state_dict(), "cfg": cfg}, best_path)
        elapsed = elapsed_prev + (time.time() - t0)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": epoch, "best": stopper.best,
                    "counter": stopper.counter, "history": history, "elapsed": elapsed},
                   state_path)
        with open(hist_path, "w") as f:
            json.dump({"history": history, "runtime_sec": elapsed}, f, indent=2)
        if stopper.should_stop:
            print(f"FINISHED early-stop best={stopper.best:.4f} elapsed={elapsed:.1f}s"); return
        if time.time() - t0 > budget:
            print(f"BUDGET epoch={epoch} best={stopper.best:.4f}"); return
    print(f"FINISHED all-epochs best={stopper.best:.4f} elapsed={elapsed_prev + time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--budget", type=float, default=30.0)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, args.budget)
