"""Chronological splitting by DATE (works for pooled panels). Never random."""
from __future__ import annotations

import numpy as np
import pandas as pd


def chronological_split(index, train_frac=0.6, val_frac=0.2, embargo_days=2):
    """Return dict of date arrays: train, val, test. Embargo drops dates at each boundary
    so labels that look 1 day ahead cannot straddle two splits."""
    dates = np.array(sorted(pd.DatetimeIndex(index).unique()))
    n = len(dates)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return {"train": dates[: max(a - embargo_days, 0)],
            "val": dates[a: max(b - embargo_days, a)],
            "test": dates[b:]}


def take(df: pd.DataFrame, dates) -> pd.DataFrame:
    return df[df.index.isin(dates)]


def expanding_window_splits(dates, n_splits=5, min_train_frac=0.4, embargo_days=2):
    """Walk-forward: train on everything before fold, test on the next block."""
    dates = np.array(sorted(pd.DatetimeIndex(dates).unique()))
    n = len(dates)
    start = int(n * min_train_frac)
    block = (n - start) // n_splits
    out = []
    for k in range(n_splits):
        tr_end = start + k * block
        te_end = n if k == n_splits - 1 else tr_end + block
        out.append((dates[: max(tr_end - embargo_days, 0)], dates[tr_end:te_end]))
    return out
