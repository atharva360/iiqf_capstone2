"""Phase C: classifiers, metrics, walk-forward evaluation, cost-adjusted economic check.
All preprocessing lives inside sklearn Pipelines so it is fit on training data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .splits import take


def get_models(seed: int = 42, rf_trees: int = 300) -> dict:
    models = {
        "majority": Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        "logreg": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                            ("clf", LogisticRegression(C=0.1, max_iter=1000))]),
        "decision_tree": Pipeline([("imp", SimpleImputer(strategy="median")),
                                   ("clf", DecisionTreeClassifier(max_depth=4, min_samples_leaf=50,
                                                                  random_state=seed))]),
        "random_forest": Pipeline([("imp", SimpleImputer(strategy="median")),
                                   ("clf", RandomForestClassifier(n_estimators=rf_trees, max_depth=6,
                                                                  min_samples_leaf=30, n_jobs=-1,
                                                                  random_state=seed))]),
        "hist_gb": Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("clf", HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                                    max_iter=200, l2_regularization=1.0,
                                                                    random_state=seed))]),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("clf", XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                            subsample=0.8, colsample_bytree=0.8,
                                                            eval_metric="logloss", random_state=seed))])
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("clf", LGBMClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                              verbose=-1, random_state=seed))])
    except ImportError:
        pass
    return models


def classification_metrics(y_true, proba, threshold=0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y_true, proba) if len(np.unique(y_true)) == 2 else np.nan
    return {"accuracy": accuracy_score(y_true, pred),
            "balanced_acc": balanced_accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": auc, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "pos_rate_true": float(y_true.mean()), "n": len(y_true)}


def predict_up(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, list(model.classes_).index(1)] if 1 in model.classes_ \
        else np.zeros(len(X))


def strategy_economics(df: pd.DataFrame, proba, threshold=0.5, cost_bps=10) -> dict:
    """Long when P(up)>threshold else flat, per ticker. Costs charged on every position change.
    df needs Ticker and fwd_ret; rows must be in date order within each ticker."""
    tmp = df[["Ticker", "fwd_ret"]].copy()
    tmp["pos"] = (np.asarray(proba) > threshold).astype(float)
    daily = []
    for _, g in tmp.groupby("Ticker"):
        turn = g["pos"].diff().abs().fillna(g["pos"])
        daily.append(g["pos"] * g["fwd_ret"] - turn * cost_bps / 1e4)
    strat = pd.concat(daily).groupby(level=0).mean()
    bh = tmp.groupby(level=0)["fwd_ret"].mean()
    ann = lambda s: float((1 + s).prod() ** (252 / max(len(s), 1)) - 1)
    sharpe = lambda s: float(s.mean() / s.std() * np.sqrt(252)) if s.std() > 0 else np.nan
    return {"strategy_ann_ret": ann(strat), "strategy_sharpe": sharpe(strat),
            "buy_hold_ann_ret": ann(bh), "buy_hold_sharpe": sharpe(bh),
            "time_in_market": float(tmp["pos"].mean())}


def walk_forward_eval(factory, df, feature_cols, folds, threshold=0.5) -> pd.DataFrame:
    """factory() returns a fresh unfitted Pipeline. folds = [(train_dates, test_dates)]."""
    rows = []
    for i, (tr, te) in enumerate(folds):
        dtr, dte = take(df, tr), take(df, te)
        if dtr.empty or dte.empty:
            continue
        m = factory().fit(dtr[feature_cols], dtr["target"])
        rows.append({"fold": i, **classification_metrics(dte["target"], predict_up(m, dte[feature_cols]),
                                                         threshold)})
    return pd.DataFrame(rows)


def compare_models(models: dict, train, evalset, feature_cols, threshold=0.5, cost_bps=10):
    """Fit each model on train, score on evalset. Returns (table, fitted_models)."""
    rows, fitted = [], {}
    for name, m in models.items():
        m.fit(train[feature_cols], train["target"])
        p = predict_up(m, evalset[feature_cols])
        rows.append({"model": name, **classification_metrics(evalset["target"], p, threshold),
                     **strategy_economics(evalset, p, threshold, cost_bps)})
        fitted[name] = m
    return pd.DataFrame(rows).set_index("model"), fitted
