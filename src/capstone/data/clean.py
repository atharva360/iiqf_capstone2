"""Phase A steps 2-5: clean, document problems, build per-stock frames and a panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close"]


def clean_one(df: pd.DataFrame, ticker: str):
    """Return (clean_df, quality_report). Chronological, no shuffling, no back-fill."""
    df = df.copy().sort_index()
    rep = {"ticker": ticker, "rows_raw": int(len(df))}
    rep["duplicate_dates"] = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")]

    rep["missing_by_col"] = {c: int(v) for c, v in df[PRICE_COLS + ["Volume"]].isna().sum().items()}
    rep["nonpositive_price_rows"] = int((df[PRICE_COLS] <= 0).any(axis=1).sum())
    rep["zero_volume_days"] = int((df["Volume"] == 0).sum())
    rep["weekend_rows"] = int((df.index.dayofweek >= 5).sum())   # non-trading days present
    gaps = df.index.to_series().diff().dt.days
    rep["gaps_over_5_days"] = [str(d.date()) for d in gaps[gaps > 5].index]

    bad = df[PRICE_COLS].isna().any(axis=1) | (df[PRICE_COLS] <= 0).any(axis=1)
    df = df[~bad]
    df = df[df.index.dayofweek < 5]
    df["Volume"] = df["Volume"].fillna(0)

    # Volume outliers: flag only (do not delete real spikes)
    v = df["Volume"].replace(0, np.nan)
    z = (np.log(v) - np.log(v).mean()) / np.log(v).std()
    rep["volume_outliers_flagged"] = int((z.abs() > 4).sum())

    # Rescale O/H/L/C by Adj/Close so every price shares the same adjustment (splits, dividends)
    factor = df["Adj Close"] / df["Close"]
    for c in ["Open", "High", "Low", "Close"]:
        df[c] = df[c] * factor
    df["Ticker"] = ticker
    df["ret"] = df["Adj Close"].pct_change()
    df["log_ret"] = np.log(df["Adj Close"]).diff()

    rep["first_date"] = str(df.index.min().date())
    rep["last_date"] = str(df.index.max().date())
    rep["rows_clean"] = int(len(df))
    return df, rep


def build_panel(raw: dict[str, pd.DataFrame]):
    """Return (frames_by_ticker, panel, reports). Panel keeps the Ticker column."""
    frames, reports = {}, {}
    for t, df in raw.items():
        frames[t], reports[t] = clean_one(df, t)
    panel = pd.concat(frames.values()).sort_index(kind="stable")
    panel = panel.sort_values("Ticker", kind="stable").sort_index(kind="stable")
    # Coverage check: same window for all stocks?
    starts = {t: r["first_date"] for t, r in reports.items()}
    ends = {t: r["last_date"] for t, r in reports.items()}
    reports["_coverage"] = {"first_dates": starts, "last_dates": ends,
                            "same_window": len(set(starts.values())) == 1 and len(set(ends.values())) == 1}
    return frames, panel, reports
