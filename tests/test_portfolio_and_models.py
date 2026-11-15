import numpy as np
import pandas as pd
import pytest

from capstone.models.neural import make_sequences
from capstone.models.splits import chronological_split, take
from capstone.features.target import prepare_dataset
from capstone.portfolio.backtest import performance, run_backtest
from capstone.portfolio.optimizers import equal_weight, max_sharpe, min_variance


def _cov():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(500, 5)) * np.array([0.01, 0.02, 0.015, 0.03, 0.012])
    return a.mean(0), np.cov(a.T)


@pytest.mark.parametrize("fn", [min_variance, max_sharpe])
def test_weights_valid(fn):
    mu, cov = _cov()
    w = fn(mu, cov, 0.4)
    assert abs(w.sum() - 1) < 1e-6 and (w >= -1e-9).all() and (w <= 0.4 + 1e-6).all()


def test_min_variance_beats_equal_weight():
    mu, cov = _cov()
    wm, we = min_variance(mu, cov, 0.5), equal_weight(mu, cov)
    assert wm @ cov @ wm <= we @ cov @ we + 1e-12


def test_infeasible_cap_raises():
    mu, cov = _cov()
    with pytest.raises(ValueError):
        min_variance(mu, cov, 0.1)


def test_backtest_uses_only_past():
    """Poison future returns: weights chosen at the first OOS rebalance must not change."""
    rng = np.random.default_rng(1)
    r = pd.DataFrame(rng.normal(0.0003, 0.01, (600, 4)), columns=list("ABCD"),
                     index=pd.bdate_range("2021-01-01", periods=600))
    base = run_backtest(r, min_variance, lookback=252, rebalance_every=21, max_weight=0.5, start_row=300)
    r2 = r.copy(); r2.iloc[320:] = 0.5                                 # absurd future
    alt = run_backtest(r2, min_variance, lookback=252, rebalance_every=21, max_weight=0.5, start_row=300)
    pd.testing.assert_series_equal(base["weights"].iloc[0], alt["weights"].iloc[0])


def test_costs_reduce_return():
    rng = np.random.default_rng(2)
    r = pd.DataFrame(rng.normal(0.0003, 0.01, (600, 4)), columns=list("ABCD"),
                     index=pd.bdate_range("2021-01-01", periods=600))
    free = run_backtest(r, min_variance, max_weight=0.5, cost_bps=0, slippage_bps=0)
    paid = run_backtest(r, min_variance, max_weight=0.5, cost_bps=50, slippage_bps=50)
    assert performance(paid["returns"])["cum_return"] < performance(free["returns"])["cum_return"]


def test_sequences_stay_inside_split(panel):
    ds, cols, _ = prepare_dataset(panel)
    sp = chronological_split(ds.index, 0.6, 0.2, 2)
    val = take(ds, sp["val"])
    X, y, meta = make_sequences(val, cols[:5], seq_len=20)
    assert meta.index.min() >= val.index.min() and meta.index.max() <= val.index.max()
    assert X.shape[1:] == (20, 5)
    # first usable date per ticker is seq_len-1 rows after split start (no peeking back into train)
    first = val[val["Ticker"] == "A.NS"].index[19]
    assert meta[meta["Ticker"] == "A.NS"].index.min() == first
