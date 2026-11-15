"""The tests that matter most: no future information in features, correct target, safe splits."""
import numpy as np
import pandas as pd

from capstone.features.indicators import compute_indicators
from capstone.features.target import prepare_dataset
from capstone.models.splits import chronological_split, expanding_window_splits


def test_indicators_are_causal(panel):
    """Features on truncated history must equal features on full history for the same rows."""
    g = panel[panel["Ticker"] == "A.NS"]
    full = compute_indicators(g)
    cut = 700
    part = compute_indicators(g.iloc[:cut])
    pd.testing.assert_frame_equal(full.iloc[:cut], part, check_exact=False, rtol=1e-9, atol=1e-12)


def test_target_is_next_day_direction(panel):
    ds, cols, _ = prepare_dataset(panel, "Adj Close")
    g = panel[panel["Ticker"] == "A.NS"]
    row = ds[ds["Ticker"] == "A.NS"].iloc[50]
    i = g.index.get_loc(row.name)
    expected = float(g["Adj Close"].iloc[i + 1] > g["Adj Close"].iloc[i])
    assert row["target"] == expected


def test_no_target_columns_in_features(panel):
    _, cols, _ = prepare_dataset(panel)
    assert "target" not in cols and "fwd_ret" not in cols and "Ticker" not in cols


def test_no_nans_and_no_backfill(panel):
    ds, cols, _ = prepare_dataset(panel)
    assert not ds[cols + ["target"]].isna().any().any()
    first = panel[panel["Ticker"] == "A.NS"].index[199]       # SMA200 needs 200 rows
    assert ds[ds["Ticker"] == "A.NS"].index.min() >= first


def test_splits_are_chronological_and_disjoint(panel):
    ds, _, _ = prepare_dataset(panel)
    sp = chronological_split(ds.index, 0.6, 0.2, 2)
    assert sp["train"].max() < sp["val"].min() < sp["val"].max() < sp["test"].min()
    assert not set(sp["train"]) & set(sp["val"]) and not set(sp["val"]) & set(sp["test"])


def test_walk_forward_never_trains_on_future(panel):
    ds, _, _ = prepare_dataset(panel)
    for tr, te in expanding_window_splits(ds.index.unique(), 4, embargo_days=2):
        assert tr.max() < te.min()
