"""Phase B: leakage-safe target and dataset builder.

Timing contract (close decision):
  row t features use data up to Close(t).
  target(t) = 1 if Close(t+1) > Close(t) else 0.
  fwd_ret(t) = Close(t+1)/Close(t) - 1   <- used ONLY for the economic check, never a feature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import compute_indicators

NON_FEATURE_COLS = ["Ticker", "target", "fwd_ret"]


def prepare_dataset(panel: pd.DataFrame, price_col: str = "Adj Close",
                    extra_feature_lag: int = 0, min_history_rows: int = 200):
    """Return (dataset, feature_cols, latest).
    dataset: rows with complete features and a known target.
    latest : last row per ticker (features only, target unknown) for live prediction."""
    parts = []
    for t, g in panel.groupby("Ticker", sort=False):
        g = g.sort_index()
        feats = compute_indicators(g)
        if extra_feature_lag:
            feats = feats.shift(extra_feature_lag)          # strictly past info only
        nxt = g[price_col].shift(-1)
        feats["fwd_ret"] = nxt / g[price_col] - 1
        feats["target"] = (nxt > g[price_col]).astype(float).where(nxt.notna())
        feats["Ticker"] = t
        feats["Close"] = g["Close"]                          # kept for liquidity/momentum later
        feats["Volume"] = g["Volume"]
        parts.append(feats.iloc[min_history_rows - 1:] if min_history_rows else feats)
    full = pd.concat(parts).sort_index(kind="stable")

    feature_cols = [c for c in full.columns if c not in NON_FEATURE_COLS + ["Close", "Volume"]]
    assert not set(feature_cols) & {"target", "fwd_ret"}, "leakage: target/fwd_ret in features"

    latest = full.groupby("Ticker").tail(1).dropna(subset=feature_cols)
    dataset = full.dropna(subset=feature_cols + ["target", "fwd_ret"])   # no back-filling
    return dataset, feature_cols, latest
