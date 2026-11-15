"""Phase H: transparent, rule-based recommendation engine. Research prototype only."""
from __future__ import annotations

import numpy as np
import pandas as pd

DISCLAIMER = ("RESEARCH PROTOTYPE - NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain and "
              "can be wrong. Back-tests do not guarantee future results. Assess suitability yourself.")

# Documented score weights per investor profile (sum to 1). Edit here, explain in report.
PROFILE_WEIGHTS = {
    "conservative": {"p_up": 0.15, "confidence": 0.10, "fc_ret": 0.10, "low_vol": 0.35,
                     "momentum": 0.05, "liquidity": 0.15, "low_drawdown": 0.10},
    "balanced":     {"p_up": 0.25, "confidence": 0.10, "fc_ret": 0.15, "low_vol": 0.20,
                     "momentum": 0.10, "liquidity": 0.10, "low_drawdown": 0.10},
    "growth":       {"p_up": 0.30, "confidence": 0.10, "fc_ret": 0.20, "low_vol": 0.05,
                     "momentum": 0.20, "liquidity": 0.10, "low_drawdown": 0.05},
}


def _pct_rank(s: pd.Series) -> pd.Series:
    return s.rank(pct=True) if len(s) > 1 else pd.Series(0.5, index=s.index)


def recommend(stocks: pd.DataFrame, profile: str, filters: dict, max_weight=0.3,
              model_date: str = "") -> dict:
    """stocks (index=ticker) needs: p_up, fc_ret, fc_vol, momentum, avg_value_traded,
    max_dd_1y (positive number), ann_vol, data_ok (bool). Returns dict with ranked table + summary."""
    w = PROFILE_WEIGHTS[profile]
    df = stocks.copy()
    reasons = {t: [] for t in df.index}
    excluded = {}
    for t, r in df.iterrows():
        if not r.get("data_ok", True):
            excluded[t] = "data-quality flag"
        elif r["ann_vol"] > filters["max_ann_vol"]:
            excluded[t] = f"volatility {r['ann_vol']:.0%} > limit {filters['max_ann_vol']:.0%}"
        elif r["avg_value_traded"] < filters["min_avg_value_traded"]:
            excluded[t] = "liquidity below limit"
        elif r["max_dd_1y"] > filters["max_drawdown"]:
            excluded[t] = f"1y drawdown {r['max_dd_1y']:.0%} > limit {filters['max_drawdown']:.0%}"
    keep = df.drop(index=list(excluded))
    if keep.empty:
        return {"ranked": pd.DataFrame(), "excluded": excluded, "weights": pd.Series(dtype=float),
                "profile": profile, "model_date": model_date, "disclaimer": DISCLAIMER}

    comp = pd.DataFrame({
        "p_up": _pct_rank(keep["p_up"]),
        "confidence": _pct_rank((keep["p_up"] - 0.5).abs() * 2),
        "fc_ret": _pct_rank(keep["fc_ret"]),
        "low_vol": 1 - _pct_rank(keep["fc_vol"]),
        "momentum": _pct_rank(keep["momentum"]),
        "liquidity": _pct_rank(keep["avg_value_traded"]),
        "low_drawdown": 1 - _pct_rank(keep["max_dd_1y"]),
    })
    contrib = comp * pd.Series(w)
    score = contrib.sum(axis=1)
    ranked = keep.assign(score=score).sort_values("score", ascending=False)
    ranked["top_reasons"] = [
        ", ".join(f"{k} ({contrib.loc[t, k]:.2f})" for k in contrib.loc[t].nlargest(3).index)
        for t in ranked.index]

    # Suggested weights: score / vol, capped, renormalised
    raw = (ranked["score"] / ranked["fc_vol"].clip(lower=1e-4))
    wts = (raw / raw.sum()).to_numpy().copy()
    cap = max(max_weight, 1 / len(wts))
    for _ in range(50):
        over = wts > cap + 1e-12
        if not over.any():
            break
        excess = (wts[over] - cap).sum()
        wts[over] = cap
        room = ~over & (wts < cap - 1e-12)
        if not room.any():
            break
        wts[room] += excess * wts[room] / wts[room].sum()
    weights = pd.Series(wts / wts.sum(), index=ranked.index, name="suggested_weight")
    return {"ranked": ranked, "excluded": excluded, "weights": weights, "profile": profile,
            "score_weights": w, "model_date": model_date, "disclaimer": DISCLAIMER,
            "risk_summary": {"weighted_fc_vol": float((weights * ranked["fc_vol"]).sum()),
                             "n_selected": int(len(ranked)), "n_excluded": len(excluded)}}
