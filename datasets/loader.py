"""Data loading, preprocessing, and chronological splitting.

Supports the standard long-term forecasting CSVs (ETT, Electricity,
Exchange, Weather, Traffic, Solar; first column a datetime) and the
PEMS/METR .npz files. Also provides a controllable synthetic generator
used for the small-scale controlled study.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class StandardScaler:
    """Channel-wise standardization fit on the training split only."""

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = x.std(axis=0, keepdims=True) + 1e-8
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean


class WindowDataset(Dataset):
    """Sliding lookback/horizon windows over a (T, C) array, stride 1."""

    def __init__(self, data: np.ndarray, lookback: int, horizon: int):
        self.data = torch.as_tensor(data, dtype=torch.float32)
        self.lookback, self.horizon = lookback, horizon

    def __len__(self) -> int:
        return max(0, self.data.shape[0] - self.lookback - self.horizon + 1)

    def __getitem__(self, idx: int):
        x = self.data[idx : idx + self.lookback]
        y = self.data[idx + self.lookback : idx + self.lookback + self.horizon]
        return x, y


def chrono_splits(
    n: int, train_frac: float = 0.7, val_frac: float = 0.1
) -> tuple[slice, slice, slice]:
    """Chronological train/val/test index slices."""
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    return slice(0, t_end), slice(t_end, v_end), slice(v_end, n)


def load_csv_dataset(
    path: str,
    lookback: int,
    horizon: int,
    train_frac: float = 0.7,
    val_frac: float = 0.1,
    cal_frac_of_train: float = 0.10,
    conf_frac_of_train: float = 0.05,
):
    """Load a benchmark CSV and return datasets + scaler.

    Returns dict with keys: train, cal, conf, val, test (WindowDataset)
    and 'scaler'. Calibration/conformal folds are the chronological tail
    of the training region, so no window used for bootstrap material or
    conformal scores overlaps the test period.
    """
    df = pd.read_csv(path)
    if not np.issubdtype(df.dtypes.iloc[0], np.number):
        df = df.iloc[:, 1:]  # drop datetime column
    raw = df.to_numpy(dtype=np.float64)
    tr, va, te = chrono_splits(len(raw), train_frac, val_frac)
    scaler = StandardScaler().fit(raw[tr])
    data = scaler.transform(raw)

    train_region = data[tr]
    n_tr = len(train_region)
    conf_start = int(n_tr * (1 - conf_frac_of_train))
    cal_start = int(n_tr * (1 - conf_frac_of_train - cal_frac_of_train))

    return {
        "train": WindowDataset(train_region[:cal_start], lookback, horizon),
        "cal": WindowDataset(train_region[cal_start:conf_start], lookback, horizon),
        "conf": WindowDataset(train_region[conf_start:], lookback, horizon),
        "val": WindowDataset(data[va], lookback, horizon),
        "test": WindowDataset(data[te], lookback, horizon),
        "scaler": scaler,
    }


def make_synthetic(
    n_steps: int = 6000,
    n_channels: int = 7,
    seed: int = 2021,
) -> np.ndarray:
    """Multivariate synthetic series with known heteroscedastic structure.

    Each channel mixes two seasonalities, a slow trend, cross-channel
    coupling, an AR(2) noise process, and regime-dependent noise scale
    (variance doubles in the 'hard' regime). The regime indicator makes
    input-adaptive interval width measurable against ground truth.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_steps)
    x = np.zeros((n_steps, n_channels))
    regime = (np.sin(2 * np.pi * t / 977) > 0.3).astype(float)  # ~30% hard regime
    for c in range(n_channels):
        p1, p2 = rng.uniform(20, 30), rng.uniform(90, 140)
        amp1, amp2 = rng.uniform(0.6, 1.4), rng.uniform(0.3, 0.9)
        trend = rng.uniform(-0.5, 0.5) * t / n_steps
        base = amp1 * np.sin(2 * np.pi * t / p1 + rng.uniform(0, 6.28)) + amp2 * np.sin(
            2 * np.pi * t / p2 + rng.uniform(0, 6.28)
        )
        ar = np.zeros(n_steps)
        e = rng.normal(0, 0.25, n_steps) * (1.0 + regime)  # heteroscedastic
        for i in range(2, n_steps):
            ar[i] = 0.55 * ar[i - 1] - 0.15 * ar[i - 2] + e[i]
        x[:, c] = base + trend + ar
    # cross-channel coupling
    mix = np.eye(n_channels) + 0.15 * rng.normal(size=(n_channels, n_channels))
    return x @ mix.T
