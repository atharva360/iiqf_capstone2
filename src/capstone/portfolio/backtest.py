"""Phase G: chronological back-test. Estimates at each rebalance use ONLY past returns.

Timing: at rebalance row t, mu/cov are estimated from rows [t-lookback, t-1]; new weights
apply to returns from row t onward. Turnover cost is charged on the rebalance day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def run_backtest(returns: pd.DataFrame, strategy, lookback=252, rebalance_every=21,
                 max_weight=0.3, cost_bps=10, slippage_bps=5, rf_annual=0.06, start_row=None):
    """returns: daily simple returns, columns=tickers, no NaN. start_row: first OOS row index."""
    n_assets = returns.shape[1]
    start = max(lookback, start_row or lookback)
    w = np.full(n_assets, 1 / n_assets)
    daily, weights_log, turns, costs = [], [], [], []
    for t in range(start, len(returns)):
        r = returns.iloc[t].to_numpy()
        turnover = cost = 0.0
        if (t - start) % rebalance_every == 0:
            hist = returns.iloc[t - lookback: t]                      # past only
            mu, cov = hist.mean().to_numpy(), hist.cov().to_numpy()
            try:
                if strategy.__name__ == "max_sharpe":
                    new_w = strategy(mu, cov, max_weight, rf_annual / 252)
                else:
                    new_w = strategy(mu, cov, max_weight)
            except ValueError:
                raise
            turnover = float(np.abs(new_w - w).sum())
            cost = turnover * (cost_bps + slippage_bps) / 1e4
            w = new_w
            weights_log.append(pd.Series(w, index=returns.columns, name=returns.index[t]))
        port = float(w @ r) - cost
        daily.append((returns.index[t], port))
        turns.append(turnover); costs.append(cost)
        w = w * (1 + r) / (1 + float(w @ r))                          # drift between rebalances
    out = pd.Series(dict(daily), name="net_return")
    return {"returns": out, "weights": pd.DataFrame(weights_log),
            "turnover": pd.Series(turns, index=out.index), "costs": pd.Series(costs, index=out.index)}


def performance(r: pd.Series, rf_annual=0.06, turnover=None, costs=None) -> dict:
    eq = (1 + r).cumprod()
    years = max(len(r) / 252, 1e-9)
    ann_ret = float(eq.iloc[-1] ** (1 / years) - 1)
    vol = float(r.std() * np.sqrt(252))
    dd = eq / eq.cummax() - 1
    downside = r[r < 0].std() * np.sqrt(252)
    out = {"cum_return": float(eq.iloc[-1] - 1), "ann_return": ann_ret, "ann_vol": vol,
           "sharpe": (ann_ret - rf_annual) / vol if vol > 0 else np.nan,
           "max_drawdown": float(dd.min()),
           "sortino": (ann_ret - rf_annual) / downside if downside and downside > 0 else np.nan}
    if turnover is not None:
        out["total_turnover"] = float(turnover.sum())
    if costs is not None:
        out["total_cost_drag"] = float(costs.sum())
    return out
