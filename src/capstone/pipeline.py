"""Phase functions A-H. Each reads/writes a shared `state` dict and saves tables to reports/tables.
Agents (agents/workflow.py) are thin wrappers around these; you can also call them directly."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import reports_dir, resolve
from .data.acquire import download_all
from .data.clean import build_panel
from .data.synthetic import make_synthetic_frames
from .explain import importance as imp
from .features.target import prepare_dataset
from .forecast.timeseries import forecast_ticker, stationarity_report
from .models import classifiers as clf
from .models import neural
from .models.splits import chronological_split, expanding_window_splits, take
from .portfolio.backtest import performance, run_backtest
from .portfolio.optimizers import STRATEGIES
from .recommend.engine import recommend


def _save(df: pd.DataFrame, name: str):
    df.to_csv(reports_dir("tables") / f"{name}.csv")


# ---------------- Phase A ----------------
def phase_a(state, cfg, offline=False):
    d = cfg["data"]
    if offline:
        raw, bench = make_synthetic_frames(d["tickers"], d["start"], d["end"], cfg["project"]["seed"])
        failures = {}
    else:
        raw, failures = download_all(d["tickers"], d["start"], d["end"], d["auto_adjust"])
        from .data.acquire import download_one
        bench = download_one(d["benchmark"], d["start"], d["end"], True)
    frames, panel, reports = build_panel(raw)
    reports["_failures"] = failures
    reports["_modelling_price"] = d["modelling_price"]
    reports["_offline_synthetic"] = offline
    panel.to_csv(resolve(cfg, "interim") / "panel.csv")
    (reports_dir("tables") / "data_quality.json").write_text(json.dumps(reports, indent=2, default=str))
    state.update(frames=frames, panel=panel, bench=bench, quality=reports)
    return {"n_tickers": len(frames), "rows": len(panel), "same_window": reports["_coverage"]["same_window"],
            "failures": failures}


# ---------------- Phase B ----------------
def phase_b(state, cfg):
    f = cfg["features"]
    ds, cols, latest = prepare_dataset(state["panel"], cfg["data"]["modelling_price"],
                                       f["extra_feature_lag"], f["min_history_rows"])
    ds.to_csv(resolve(cfg, "processed") / "dataset.csv")
    state.update(dataset=ds, feature_cols=cols, latest=latest)
    return {"rows": len(ds), "n_features": len(cols), "up_share": float(ds["target"].mean())}


# ---------------- Phase C ----------------
def phase_c(state, cfg):
    ds, cols, s = state["dataset"], state["feature_cols"], cfg["split"]
    sp = chronological_split(ds.index, s["train_frac"], s["val_frac"], s["embargo_days"])
    train, val, test = (take(ds, sp[k]) for k in ("train", "val", "test"))
    models = clf.get_models(cfg["project"]["seed"], cfg["models"]["rf_trees"])
    thr, cost = cfg["models"]["prob_threshold"], cfg["models"]["cost_bps"]
    val_tbl, fitted = clf.compare_models(models, train, val, cols, thr, cost)
    # Walk-forward on train+val for stability (no test data)
    folds = expanding_window_splits(np.concatenate([sp["train"], sp["val"]]), s["walk_forward_splits"],
                                    embargo_days=s["embargo_days"])
    pool = pd.concat([train, val])
    wf = {n: clf.walk_forward_eval(lambda n=n: clf.get_models(cfg["project"]["seed"],
                                                              cfg["models"]["rf_trees"])[n],
                                   pool, cols, folds, thr)[["accuracy", "f1", "roc_auc"]].mean()
          for n in models}
    wf_tbl = pd.DataFrame(wf).T
    best = val_tbl.drop(index="majority").sort_values("roc_auc", ascending=False).index[0]   # chosen on VAL
    _save(val_tbl, "phase_c_validation_metrics")
    _save(wf_tbl, "phase_c_walk_forward")
    state.update(split=sp, train=train, val=val, test=test, models_fitted=fitted, best_model=best,
                 val_table=val_tbl)
    return {"best_on_validation": best, "val_auc": float(val_tbl.loc[best, "roc_auc"]),
            "baseline_val_acc": float(val_tbl.loc["majority", "accuracy"])}


# ---------------- Phase D ----------------
def phase_d(state, cfg):
    cols, k = state["feature_cols"], cfg["models"]["compact_feature_count"]
    model = state["models_fitted"][state["best_model"]]
    tbl = imp.ranked_indicator_table(model, state["train"], state["val"], cols, cfg["project"]["seed"])
    compact = imp.select_compact(tbl, state["train"][cols], k)
    imp.freeze(compact, reports_dir("tables") / "frozen_features.json",
               {"selected_on": "validation", "model": state["best_model"]})
    pairs = imp.correlated_pairs(state["train"][cols])
    shap_s = imp.shap_global(model, state["val"][cols])
    if shap_s is not None:
        tbl = tbl.join(shap_s.rename("mean_abs_shap"))
    _save(tbl, "phase_d_ranked_indicators")
    _save(pairs, "phase_d_correlated_pairs")
    state.update(compact=compact, indicator_table=tbl)
    return {"compact": compact, "shap": shap_s is not None}


# ---------------- Phase E ----------------
def phase_e(state, cfg):
    cols, train, val, test = state["compact"], state["train"], state["val"], state["test"]
    thr, cost = cfg["models"]["prob_threshold"], cfg["models"]["cost_bps"]
    # Best conventional model retrained on compact set, same train/val/test
    conv = clf.get_models(cfg["project"]["seed"], cfg["models"]["rf_trees"])[state["best_model"]]
    conv.fit(train[cols], train["target"])
    p_conv = clf.predict_up(conv, test[cols])
    p_nn, info = neural.train_neural(train, val, test, cols, cfg["neural"], cfg["project"]["seed"])
    rows = {}
    for name, p in {f"conventional_{state['best_model']}": p_conv, "neural_net": p_nn}.items():
        rows[name] = {**clf.classification_metrics(test["target"], p, thr),
                      **clf.strategy_economics(test, p, thr, cost)}
    tbl = pd.DataFrame(rows).T
    _save(tbl, "phase_e_test_comparison")
    (reports_dir("tables") / "phase_e_nn_info.json").write_text(json.dumps(info, indent=2, default=str))
    state.update(test_table=tbl, nn_info=info, conv_model=conv)
    return {"nn_backend": info["backend"], "test_auc_conv": float(tbl.iloc[0]["roc_auc"]),
            "test_auc_nn": float(tbl.iloc[1]["roc_auc"])}


# ---------------- Phase F ----------------
def phase_f(state, cfg):
    panel, results, latest_rows = state["panel"], {}, {}
    for t, g in panel.groupby("Ticker"):
        r = g["log_ret"].dropna()
        results[t] = forecast_ticker(r, cfg)
        latest_rows[t] = results[t]["latest"]
    st = stationarity_report(panel[panel["Ticker"] == panel["Ticker"].iloc[0]]["log_ret"])
    flat = [{"ticker": t, "kind": k, "model": m, **v}
            for t, res in results.items() for k in ("return", "vol") for m, v in res[k].items()]
    _save(pd.DataFrame(flat).set_index("ticker"), "phase_f_forecast_errors")
    state.update(forecasts=pd.DataFrame(latest_rows).T, stationarity=st)
    warns = sorted({w for r in results.values() for w in r["warnings"]})
    return {"warnings": warns, "stationarity": st}


# ---------------- Phase G ----------------
def phase_g(state, cfg):
    p, panel = cfg["portfolio"], state["panel"]
    rets = panel.pivot_table(index=panel.index, columns="Ticker", values="ret").dropna()
    start = state["split"]["test"][0]
    start_row = int(rets.index.searchsorted(pd.Timestamp(start)))
    out, summary = {}, {}
    for name, fn in STRATEGIES.items():
        res = run_backtest(rets, fn, p["lookback"], p["rebalance_every"], p["max_weight"],
                           p["cost_bps"], p["slippage_bps"], p["risk_free_annual"], start_row)
        out[name] = res
        summary[name] = performance(res["returns"], p["risk_free_annual"], res["turnover"], res["costs"])
    b = state["bench"]
    bc = b["Adj Close"] if "Adj Close" in b else b["Close"]
    br = bc.pct_change().reindex(out["equal_weight"]["returns"].index).dropna()
    summary["benchmark_index"] = performance(br, p["risk_free_annual"])
    tbl = pd.DataFrame(summary).T
    _save(tbl, "phase_g_performance")
    for name, res in out.items():
        res["weights"].to_csv(reports_dir("tables") / f"phase_g_weights_{name}.csv")
    state.update(backtests=out, perf=tbl, returns_matrix=rets)
    return {"oos_start": str(rets.index[start_row].date()), "best_sharpe": tbl["sharpe"].idxmax()}


# ---------------- Phase H ----------------
def phase_h(state, cfg):
    latest, fc, panel = state["latest"], state["forecasts"], state["panel"]
    tickers = list(latest["Ticker"])
    X = latest.set_index("Ticker")
    p_up = pd.Series(clf.predict_up(state["conv_model"], X[state["compact"]]), index=X.index)
    rows = {}
    for t in tickers:
        g = panel[panel["Ticker"] == t].tail(252)
        eq = (1 + g["ret"].fillna(0)).cumprod()
        rows[t] = {"p_up": p_up[t], "fc_ret": fc.loc[t, "fc_ret"], "fc_vol": fc.loc[t, "fc_vol"],
                   "momentum": float(g["Adj Close"].iloc[-1] / g["Adj Close"].iloc[-21] - 1),
                   "avg_value_traded": float((g["Close"] * g["Volume"]).tail(60).mean()),
                   "max_dd_1y": float(-(eq / eq.cummax() - 1).min()),
                   "ann_vol": float(g["ret"].std() * np.sqrt(252)),
                   "data_ok": state["quality"][t]["rows_clean"] > 0.95 * state["quality"][t]["rows_raw"]}
    stocks = pd.DataFrame(rows).T
    num = [c for c in stocks.columns if c != "data_ok"]
    stocks[num] = stocks[num].astype(float)
    stocks["data_ok"] = stocks["data_ok"].astype(bool)
    model_date = str(panel.index.max().date())
    recs = {prof: recommend(stocks, prof, cfg["recommend"]["filters"][prof], cfg["portfolio"]["max_weight"],
                            model_date)
            for prof in cfg["recommend"]["filters"]}
    for prof, r in recs.items():
        if not r["ranked"].empty:
            _save(r["ranked"].assign(suggested_weight=r["weights"]), f"phase_h_recommendation_{prof}")
    state.update(recommendations=recs, stock_table=stocks)
    return {p: list(r["ranked"].index[:3]) for p, r in recs.items()}
