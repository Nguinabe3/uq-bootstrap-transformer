"""Deterministic and probabilistic evaluation metrics."""
from __future__ import annotations

import numpy as np


# ---------------- point accuracy ----------------

def mae(y, yhat):
    return float(np.abs(y - yhat).mean())


def mse(y, yhat):
    return float(((y - yhat) ** 2).mean())


def rmse(y, yhat):
    return float(np.sqrt(mse(y, yhat)))


def mape(y, yhat, eps: float = 1e-8):
    return float((np.abs((y - yhat) / (np.abs(y) + eps))).mean() * 100)


def smape(y, yhat, eps: float = 1e-8):
    return float((2 * np.abs(y - yhat) / (np.abs(y) + np.abs(yhat) + eps)).mean() * 100)


# ---------------- interval quality ----------------

def picp(y, lo, hi):
    """Prediction interval coverage probability."""
    return float(((y >= lo) & (y <= hi)).mean())


def mpiw(lo, hi):
    """Mean prediction interval width."""
    return float((hi - lo).mean())


def pinaw(y, lo, hi):
    """PI normalized average width (per channel range, averaged)."""
    rng = y.reshape(-1, y.shape[-1]).max(0) - y.reshape(-1, y.shape[-1]).min(0) + 1e-8
    return float(((hi - lo) / rng).mean())


def cwc(y, lo, hi, alpha: float, eta: float = 50.0):
    """Coverage width criterion (Khosravi et al., 2011)."""
    p, w = picp(y, lo, hi), pinaw(y, lo, hi)
    nominal = 1 - alpha
    penalty = np.exp(-eta * (p - nominal)) if p < nominal else 0.0
    return float(w * (1 + penalty))


def winkler(y, lo, hi, alpha: float):
    """Mean Winkler interval score."""
    width = hi - lo
    below = 2 / alpha * (lo - y) * (y < lo)
    above = 2 / alpha * (y - hi) * (y > hi)
    return float((width + below + above).mean())


# ---------------- distributional quality ----------------

def crps_ensemble(y, traj):
    """CRPS from an ensemble, PWM estimator.

    y: (n, H, C); traj: (n, B, H, C).
    """
    term1 = np.abs(traj - y[:, None]).mean(axis=1)
    b = traj.shape[1]
    sorted_traj = np.sort(traj, axis=1)
    # E|X - X'| via order statistics: 2/(B^2) * sum_i (2i - B - 1) x_(i)
    coeff = 2 * np.arange(1, b + 1) - b - 1
    term2 = (coeff[None, :, None, None] * sorted_traj).sum(axis=1) / (b * b)
    return float((term1 - term2).mean())


def gaussian_nll(y, mean, std, eps: float = 1e-8):
    var = std ** 2 + eps
    return float((0.5 * np.log(2 * np.pi * var) + (y - mean) ** 2 / (2 * var)).mean())


def quantile_ece(y, traj, levels=None):
    """Quantile calibration error from an ensemble."""
    if levels is None:
        levels = np.arange(0.05, 1.0, 0.05)
    errs = []
    for q in levels:
        pred_q = np.quantile(traj, q, axis=1)
        emp = (y <= pred_q).mean()
        errs.append(abs(emp - q))
    return float(np.mean(errs))


def reliability_curve(y, traj, levels=None):
    """(nominal, empirical) pairs for a reliability diagram."""
    if levels is None:
        levels = np.arange(0.05, 1.0, 0.05)
    emp = [(y <= np.quantile(traj, q, axis=1)).mean() for q in levels]
    return np.asarray(levels), np.asarray(emp)


def evaluate_intervals(result: dict, alpha: float) -> dict:
    """One-call summary from a CABBootstrap.predict() result dict."""
    y, yhat = result["target"], result["point"]
    lo, hi = result["lower"], result["upper"]
    out = {
        "MAE": mae(y, yhat),
        "MSE": mse(y, yhat),
        "RMSE": rmse(y, yhat),
        "SMAPE": smape(y, yhat),
        "PICP": picp(y, lo, hi),
        "MPIW": mpiw(lo, hi),
        "PINAW": pinaw(y, lo, hi),
        "CWC": cwc(y, lo, hi, alpha),
        "Winkler": winkler(y, lo, hi, alpha),
    }
    if "trajectories" in result:
        out["CRPS"] = crps_ensemble(y, result["trajectories"])
        out["ECE"] = quantile_ece(y, result["trajectories"])
    return out


# ---------------- significance tests ----------------

def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1):
    """DM test with Newey-West variance; returns (statistic, p_value)."""
    import math

    d = loss_a - loss_b
    n = len(d)
    dbar = d.mean()
    gamma0 = ((d - dbar) ** 2).mean()
    var = gamma0
    for lag in range(1, h):
        w = 1 - lag / h
        cov = ((d[lag:] - dbar) * (d[:-lag] - dbar)).mean()
        var += 2 * w * cov
    dm = dbar / np.sqrt(var / n + 1e-12)
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(dm) / math.sqrt(2))))
    return float(dm), float(p)
