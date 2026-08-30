"""Publication-quality figures: uncertainty bands, reliability diagrams,
coverage by horizon, attention-entropy diagnostics.

Usage:
    python visualization.py --arrays runs/synthetic_cab_mbb_arrays.npz --out figs/
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def plot_interval(arrays: np.lib.npyio.NpzFile, idx: int, channel: int, path: str):
    """Forecast with calibrated uncertainty band for one test window."""
    y = arrays["target"][idx, :, channel]
    p = arrays["point"][idx, :, channel]
    lo = arrays["lower"][idx, :, channel]
    hi = arrays["upper"][idx, :, channel]
    h = np.arange(1, len(y) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    ax.fill_between(h, lo, hi, alpha=0.25, color="tab:blue", label="90% interval")
    if "trajectories" in arrays and idx < arrays["trajectories"].shape[0]:
        for b in range(0, min(20, arrays["trajectories"].shape[1])):
            ax.plot(h, arrays["trajectories"][idx, b, :, channel],
                    color="tab:blue", alpha=0.08, lw=0.5)
    ax.plot(h, y, "k-", lw=1.2, label="observed")
    ax.plot(h, p, "-", color="tab:red", lw=1.2, label="point forecast")
    ax.set_xlabel("horizon step")
    ax.set_ylabel("value (standardized)")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def plot_reliability(arrays, path: str):
    from metrics import reliability_curve
    nominal, empirical = reliability_curve(
        arrays["target"][: arrays["trajectories"].shape[0]], arrays["trajectories"]
    )
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="ideal")
    ax.plot(nominal, empirical, "o-", ms=3, color="tab:blue", label="CAB-B")
    ax.set_xlabel("nominal quantile level")
    ax.set_ylabel("empirical frequency")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def plot_coverage_by_horizon(arrays, alpha: float, path: str):
    cov = ((arrays["target"] >= arrays["lower"]) & (arrays["target"] <= arrays["upper"])).mean(axis=(0, 2))
    fig, ax = plt.subplots(figsize=(4.2, 2.4))
    ax.axhline(1 - alpha, color="k", ls="--", lw=0.8, label="nominal")
    ax.plot(np.arange(1, len(cov) + 1), cov, "-", color="tab:blue", label="empirical")
    ax.set_xlabel("horizon step")
    ax.set_ylabel("coverage")
    ax.set_ylim(max(0.5, cov.min() - 0.1), 1.0)
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def plot_entropy_diagnostic(arrays, path: str):
    ent = arrays["entropy"]
    err = np.abs(arrays["target"] - arrays["point"]).mean(axis=(1, 2))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.scatter(ent, err, s=4, alpha=0.4, color="tab:blue")
    coef = np.polyfit(ent, err, 1)
    xs = np.linspace(ent.min(), ent.max(), 50)
    ax.plot(xs, np.polyval(coef, xs), "-", color="tab:red", lw=1.2)
    rho = np.corrcoef(ent, err)[0, 1]
    ax.set_title(f"Pearson r = {rho:.2f}", fontsize=8)
    ax.set_xlabel("attention entropy score")
    ax.set_ylabel("mean |error|")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arrays", required=True)
    ap.add_argument("--out", default="figs")
    ap.add_argument("--alpha", type=float, default=0.10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    arrays = np.load(args.arrays)
    plot_interval(arrays, idx=0, channel=0, path=os.path.join(args.out, "interval.pdf"))
    plot_reliability(arrays, os.path.join(args.out, "reliability.pdf"))
    plot_coverage_by_horizon(arrays, args.alpha, os.path.join(args.out, "coverage_h.pdf"))
    plot_entropy_diagnostic(arrays, os.path.join(args.out, "entropy.pdf"))
    print(f"figures written to {args.out}/")
