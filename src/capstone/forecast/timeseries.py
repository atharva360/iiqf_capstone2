"""Phase F: rolling-origin forecasts of NEXT-DAY RETURN and NEXT-DAY VOLATILITY.

Target is returns (stationary), not price levels. Forecasts feed Phase H (recommendation)
and, optionally, Phase G expected-return inputs.
Always compared against: zero-return and historical-mean baselines (returns),
EWMA volatility and realised proxy (volatility).
ARIMA/SARIMAX need statsmodels, GARCH needs arch; both are optional imports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def stationarity_report(returns: pd.Series) -> dict:
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except ImportError:
        return {"available": False}
    r = returns.dropna()
    return {"available": True, "adf_pvalue": float(adfuller(r)[1]), "kpss_pvalue": float(kpss(r, nlags="auto")[1])}


def rolling_origin(y: pd.Series, predict_fn, initial=504, step=5) -> pd.DataFrame:
    """predict_fn(train_series) -> one-step-ahead forecast. Origins every `step` rows.
    Each forecast uses only data BEFORE the target date. Returns actual vs forecast."""
    rows = []
    for t in range(initial, len(y), step):
        rows.append({"Date": y.index[t], "actual": y.iloc[t], "forecast": predict_fn(y.iloc[:t])})
    return pd.DataFrame(rows).set_index("Date")


def zero_forecast(train):
    return 0.0


def mean_forecast(train, window=252):
    return float(train.iloc[-window:].mean())


def arima_forecast(order=(1, 0, 1)):
    def fn(train):
        from statsmodels.tsa.arima.model import ARIMA
        res = ARIMA(train.iloc[-756:].to_numpy(), order=order).fit()
        return float(res.forecast(1)[0])
    return fn


def garch_forecast(p=1, q=1, asymmetric=False):
    def fn(train):
        from arch import arch_model
        am = arch_model(train.iloc[-756:] * 100, vol="GARCH", p=p, o=1 if asymmetric else 0, q=q,
                        mean="Constant", dist="normal")
        res = am.fit(disp="off")
        return float(np.sqrt(res.forecast(horizon=1).variance.iloc[-1, 0]) / 100)
    return fn


def ewma_vol_forecast(lam=0.94):
    def fn(train):
        r2 = train.iloc[-756:] ** 2
        return float(np.sqrt(r2.ewm(alpha=1 - lam, adjust=False).mean().iloc[-1]))
    return fn


def return_errors(df: pd.DataFrame) -> dict:
    e = df["actual"] - df["forecast"]
    return {"mae": float(e.abs().mean()), "rmse": float(np.sqrt((e ** 2).mean()))}


def vol_errors(df: pd.DataFrame) -> dict:
    """Realised proxy = |return| (noisy but unbiased up to a constant). QLIKE on squared proxy."""
    proxy2 = df["actual"] ** 2
    f2 = (df["forecast"] ** 2).clip(lower=1e-12)
    qlike = float((np.log(f2) + proxy2 / f2).mean())
    rmse = float(np.sqrt(((df["actual"].abs() - df["forecast"]) ** 2).mean()))
    return {"rmse_vs_abs_ret": rmse, "qlike": qlike}


def forecast_ticker(returns: pd.Series, cfg: dict) -> dict:
    """Evaluate return and vol models for one ticker, plus a latest forecast for Phase H."""
    fc = cfg["forecast"]
    init, step = fc["initial_window"], fc["step"]
    out = {"return": {}, "vol": {}, "warnings": []}
    models_r = {"zero": zero_forecast, "hist_mean": mean_forecast}
    try:
        import statsmodels  # noqa: F401
        models_r["arima_1_0_1"] = arima_forecast((1, 0, 1))
    except ImportError:
        out["warnings"].append("statsmodels missing: ARIMA skipped")
    models_v = {"ewma": ewma_vol_forecast(fc["ewma_lambda"])}
    try:
        import arch  # noqa: F401
        models_v["garch_1_1"] = garch_forecast()
        models_v["gjr_garch"] = garch_forecast(asymmetric=True)
    except ImportError:
        out["warnings"].append("arch missing: GARCH skipped")

    for name, fn in models_r.items():
        out["return"][name] = return_errors(rolling_origin(returns, fn, init, step))
    for name, fn in models_v.items():
        out["vol"][name] = vol_errors(rolling_origin(returns, fn, init, step))

    best_v = min(out["vol"], key=lambda k: out["vol"][k]["qlike"])
    best_r = min(out["return"], key=lambda k: out["return"][k]["rmse"])
    out["latest"] = {"fc_ret": models_r[best_r](returns), "fc_vol": models_v[best_v](returns),
                     "return_model": best_r, "vol_model": best_v}
    return out
