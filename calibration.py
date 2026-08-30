"""Standalone calibration utilities: reliability data, ECE, coverage-by-horizon.

Also implements the online (ACI-style) update of the conformal quantile
for streaming deployment.
"""
from __future__ import annotations

import numpy as np

from metrics import reliability_curve, quantile_ece, picp


def coverage_by_horizon(result: dict) -> np.ndarray:
    """Empirical coverage per horizon step h. Returns (H,) array."""
    y, lo, hi = result["target"], result["lower"], result["upper"]
    return (((y >= lo) & (y <= hi)).mean(axis=(0, 2)))


def coverage_by_entropy_bin(result: dict, n_bins: int = 5):
    """Coverage and mean width stratified by attention-entropy quintile."""
    ent = result["entropy"]
    edges = np.quantile(ent, np.linspace(0, 1, n_bins + 1))
    cov, width = [], []
    for k in range(n_bins):
        m = (ent >= edges[k]) & (ent <= edges[k + 1])
        if m.sum() == 0:
            cov.append(np.nan); width.append(np.nan); continue
        cov.append(picp(result["target"][m], result["lower"][m], result["upper"][m]))
        width.append(float((result["upper"][m] - result["lower"][m]).mean()))
    return np.asarray(cov), np.asarray(width)


class OnlineConformal:
    """ACI-style online update of the per-horizon inflation quantile."""

    def __init__(self, q_init: np.ndarray, alpha: float, eta: float = 0.02):
        self.q = q_init.astype(float).copy()
        self.alpha, self.eta = alpha, eta

    def update(self, missed: np.ndarray) -> np.ndarray:
        """missed: (H,) booleans - whether truth fell outside at each h."""
        self.q += self.eta * (missed.astype(float) - self.alpha)
        return self.q
