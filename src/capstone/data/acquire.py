"""Phase A step 1: download daily OHLCV from Yahoo Finance (one frame per ticker)."""
from __future__ import annotations

import pandas as pd


def download_one(ticker: str, start: str, end: str, auto_adjust: bool = False) -> pd.DataFrame:
    import yfinance as yf  # lazy: offline demo does not need it

    df = yf.download(ticker, start=start, end=end, auto_adjust=auto_adjust,
                     progress=False, actions=False)
    if df is None or df.empty:
        raise ValueError(f"No data for {ticker}. Check ticker/exchange suffix (.NS = NSE).")
    if isinstance(df.columns, pd.MultiIndex):       # newer yfinance returns MultiIndex
        df.columns = df.columns.get_level_values(0)
    df.index.name = "Date"
    df.index = pd.to_datetime(df.index).tz_localize(None)
    if "Adj Close" not in df.columns:               # auto_adjust=True case
        df["Adj Close"] = df["Close"]
    return df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]


def download_all(tickers: list[str], start: str, end: str, auto_adjust: bool = False):
    """Return (raw_frames, failures). A failed ticker is recorded, not silently dropped."""
    raw, failures = {}, {}
    for t in tickers:
        try:
            raw[t] = download_one(t, start, end, auto_adjust)
        except Exception as e:  # noqa: BLE001
            failures[t] = str(e)
    return raw, failures
