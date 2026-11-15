"""Synthetic OHLCV so the whole pipeline runs and tests pass with no internet.
NOT real data. Never use for conclusions."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_frames(tickers, start, end, seed=7):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    market = rng.normal(0.0004, 0.010, n)
    frames = {}
    for t in tickers:
        r = 0.6 * market + rng.normal(0.0002, 0.012, n)
        close = 100 * np.exp(np.cumsum(r))
        open_ = close * (1 + rng.normal(0, 0.003, n))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, n)))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, n)))
        vol = rng.integers(1_000_000, 5_000_000, n)
        df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close,
                           "Adj Close": close, "Volume": vol}, index=idx)
        df.index.name = "Date"
        frames[t] = df
    bench = pd.DataFrame({"Close": 100 * np.exp(np.cumsum(market))}, index=idx)
    bench.index.name = "Date"
    return frames, bench
