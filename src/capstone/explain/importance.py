"""Phase D: which indicators matter. Importance is NOT causality.
Selection uses train (fit) + validation (score) ONLY. Freeze the list, then touch test."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..features.indicators import describe_feature


def permutation_table(model, X_val, y_val, seed=42, n_repeats=10) -> pd.DataFrame:
    r = permutation_importance(model, X_val, y_val, n_repeats=n_repeats, random_state=seed,
                               scoring="roc_auc", n_jobs=-1)
    return pd.DataFrame({"importance": r.importances_mean, "std": r.importances_std},
                        index=X_val.columns)


def l1_selection(X_train, y_train, C=0.05) -> pd.Series:
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_train))
    lr = LogisticRegression(penalty="l1", solver="liblinear", C=C).fit(Xs, y_train)
    return pd.Series(lr.coef_[0], index=X_train.columns)


def rfe_selection(X_train, y_train, n_keep=10) -> list[str]:
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X_train))
    rfe = RFE(LogisticRegression(C=0.1, max_iter=1000), n_features_to_select=n_keep).fit(Xs, y_train)
    return list(X_train.columns[rfe.support_])


def correlated_pairs(X_train, threshold=0.9) -> pd.DataFrame:
    c = X_train.corr().abs()
    rows = [(a, b, c.loc[a, b]) for i, a in enumerate(c.columns) for b in c.columns[i + 1:]
            if c.loc[a, b] >= threshold]
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "abs_corr"]).sort_values(
        "abs_corr", ascending=False)


def shap_global(model_pipeline, X_sample: pd.DataFrame, max_rows=2000):
    """Optional. Returns mean |SHAP| per feature or None if shap not installed / unsupported."""
    try:
        import shap
    except ImportError:
        return None
    clf = model_pipeline.steps[-1][1]
    Xt = pd.DataFrame(model_pipeline[:-1].transform(X_sample), columns=X_sample.columns,
                      index=X_sample.index).iloc[-max_rows:] if len(model_pipeline.steps) > 1 \
        else X_sample.iloc[-max_rows:]
    try:
        vals = shap.TreeExplainer(clf).shap_values(Xt)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(vals, list):
        vals = vals[1]
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[..., 1]
    return pd.Series(np.abs(vals).mean(axis=0), index=Xt.columns)


def ranked_indicator_table(model, train, val, feature_cols, seed=42) -> pd.DataFrame:
    """Permutation importance on VALIDATION + direction from train correlation with target."""
    perm = permutation_table(model, val[feature_cols], val["target"].astype(int), seed)
    direction = train[feature_cols].corrwith(train["target"]).apply(
        lambda x: "higher -> more likely UP" if x > 0.01 else
        ("higher -> more likely DOWN" if x < -0.01 else "no clear direction"))
    out = perm.join(direction.rename("direction"))
    out["family"], out["business_explanation"] = zip(*[describe_feature(f) for f in out.index])
    return out.sort_values("importance", ascending=False)


def select_compact(table: pd.DataFrame, X_train: pd.DataFrame, k=10, corr_threshold=0.9) -> list[str]:
    """Walk the ranking, skip any feature highly correlated (on TRAIN) with one already kept."""
    corr = X_train.corr().abs()
    kept: list[str] = []
    for f in table.index:
        if all(corr.loc[f, g] < corr_threshold for g in kept):
            kept.append(f)
        if len(kept) == k:
            break
    return kept


def freeze(features: list[str], path: Path, meta: dict | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"features": features, **(meta or {})}, indent=2))
