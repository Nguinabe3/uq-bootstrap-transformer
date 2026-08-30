"""CAB-B: Conformalized Attention-modulated Block Bootstrap.

Post hoc uncertainty quantification wrapper for a trained transformer
forecaster. Three stages:
  1. residual harvesting + attention-entropy difficulty scores,
  2. attention-modulated moving-block bootstrap of standardized residuals,
  3. horizon-wise split-conformal calibration.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


class CABBootstrap:
    def __init__(
        self,
        model,
        n_boot: int = 200,
        block_len: int | None = None,  # default ceil(n ** (1/3))
        alpha: float = 0.10,
        ridge: float = 1e-2,
        variant: str = "mbb",  # 'mbb' | 'iid' | 'stationary'
        use_attention: bool = True,
        simultaneous: bool = False,  # True: simultaneous-over-channels coverage
        device: str = "cpu",
        seed: int = 2021,
    ):
        self.model = model.to(device).eval()
        self.n_boot, self.block_len, self.alpha = n_boot, block_len, alpha
        self.ridge, self.variant, self.use_attention = ridge, variant, use_attention
        self.simultaneous = simultaneous
        self.device = device
        self.rng = np.random.default_rng(seed)

    # ---------------- Stage 1: residual harvesting ----------------

    @torch.no_grad()
    def _forward(self, loader: DataLoader):
        preds, targets, scores = [], [], []
        for x, y in loader:
            x = x.to(self.device)
            out, attn = self.model(x, return_attention=True)
            preds.append(out.cpu().numpy())
            targets.append(y.numpy())
            scores.append(
                self.model.attention_entropy(attn, self.model.n_channels).cpu().numpy()
            )
        return (
            np.concatenate(preds),
            np.concatenate(targets),
            np.concatenate(scores),
        )

    def fit(self, cal_loader: DataLoader, conf_loader: DataLoader) -> "CABBootstrap":
        preds, targets, ent = self._forward(cal_loader)
        resid = targets - preds  # (n, H, C)
        self.mu = resid.mean(axis=0, keepdims=True)  # (1, H, C)
        self.sigma = resid.std(axis=0, ddof=1, keepdims=True) + 1e-8
        std_resid = (resid - self.mu) / self.sigma

        # attention-entropy modulation: log |resid| ~ a + b * z(entropy), ridge fit
        # on the STANDARDIZED score so the ridge penalty is scale-appropriate.
        self.ent_mean, self.ent_std = float(ent.mean()), float(ent.std() + 1e-8)
        if self.use_attention:
            mean_abs = np.abs(std_resid).mean(axis=(1, 2))  # (n,)
            z = (ent - self.ent_mean) / self.ent_std
            target = np.log(mean_abs + 1e-8)
            denom = (z ** 2).sum() + self.ridge * len(z)
            self.b = float((z * (target - target.mean())).sum() / denom)
            self.a = float(target.mean())
        else:
            self.a, self.b = 0.0, 0.0
        gamma = self._gamma(ent)[:, None, None]
        self.pool = std_resid / gamma  # (n, H, C) homoscedastized pool
        self.n = self.pool.shape[0]
        self.ell = self.block_len or int(np.ceil(self.n ** (1 / 3)))

        # Stage 3: conformal scores on the conformal fold
        c_preds, c_targets, c_ent = self._forward(conf_loader)
        lo, hi, _ = self._raw_interval(c_preds, c_ent)
        half = 0.5 * (hi - lo) + 1e-8
        mid = 0.5 * (hi + lo)
        exceed = (np.abs(c_targets - mid) - half) / half  # (n_conf, H, C)
        if self.simultaneous:
            score = exceed.max(axis=2)  # max over channels -> (n_conf, H)
        else:  # marginal: pool channels as additional calibration points
            score = exceed.transpose(0, 2, 1).reshape(-1, exceed.shape[1])
        n_conf = score.shape[0]
        k = min(n_conf - 1, int(np.ceil((1 - self.alpha) * (n_conf + 1))) - 1)
        self.q_h = np.sort(score, axis=0)[k]  # (H,)
        return self

    # ---------------- Stage 2: block bootstrap ----------------

    def _gamma(self, ent: np.ndarray) -> np.ndarray:
        z = (ent - self.ent_mean) / self.ent_std
        # normalize so that gamma has unit geometric mean on calibration data
        return np.exp(self.b * z)

    def _sample_indices(self, size: int) -> np.ndarray:
        """Positions into the calibration pool for `size` replicates."""
        if self.variant == "iid":
            return self.rng.integers(0, self.n, size)
        # build one long block-resampled index sequence, then pick positions
        n_blocks = int(np.ceil(self.n / self.ell)) + 1
        if self.variant == "stationary":
            lengths = self.rng.geometric(1 / self.ell, n_blocks)
        else:  # mbb
            lengths = np.full(n_blocks, self.ell)
        starts = self.rng.integers(0, self.n - self.ell + 1, n_blocks)
        seq = np.concatenate(
            [np.arange(s, min(s + l, self.n)) for s, l in zip(starts, lengths)]
        )[: self.n]
        return seq[self.rng.integers(0, len(seq), size)]

    def _raw_interval(self, preds: np.ndarray, ent: np.ndarray):
        """Raw bootstrap quantile intervals for a batch of point forecasts."""
        n_test = preds.shape[0]
        gamma = self._gamma(ent)[:, None, None]  # (n_test, 1, 1)
        idx = self._sample_indices(n_test * self.n_boot).reshape(n_test, self.n_boot)
        draws = self.pool[idx]  # (n_test, B, H, C)
        traj = preds[:, None] + self.mu[None] + self.sigma[None] * gamma[:, None] * draws
        lo = np.quantile(traj, self.alpha / 2, axis=1)
        hi = np.quantile(traj, 1 - self.alpha / 2, axis=1)
        return lo, hi, traj

    # ---------------- Inference ----------------

    @torch.no_grad()
    def predict(self, loader: DataLoader, return_trajectories: bool = False):
        """Calibrated intervals (+ trajectories) for a test loader.

        Returns dict with point, lower, upper, target, trajectories.
        """
        preds, targets, ent = self._forward(loader)
        lo, hi, traj = self._raw_interval(preds, ent)
        infl = (1.0 + self.q_h)[None, :, None]  # (1, H, 1)
        mid, half = 0.5 * (hi + lo), 0.5 * (hi - lo)
        out = {
            "point": preds,
            "lower": mid - infl * half,
            "upper": mid + infl * half,
            "target": targets,
            "entropy": ent,
        }
        if return_trajectories:
            # inflate trajectories around their midpoint for consistency
            out["trajectories"] = mid[:, None] + infl[:, None] * (traj - mid[:, None])
        return out
