"""Phase G: weight rules. Each takes (mu, cov, max_weight) and returns long-only weights summing to 1."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _check(n, max_w):
    if max_w * n < 1 - 1e-9:
        raise ValueError(f"max_weight {max_w} infeasible for {n} assets (need >= {1/n:.3f})")


def _solve(obj, n, max_w, x0=None):
    _check(n, max_w)
    x0 = np.full(n, 1 / n) if x0 is None else x0
    res = minimize(obj, x0, method="SLSQP", bounds=[(0, max_w)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(res.x, 0, max_w)
    return w / w.sum()


def equal_weight(mu, cov, max_w=1.0):
    n = len(mu)
    return np.full(n, 1 / n)


def min_variance(mu, cov, max_w=0.3):
    c = np.asarray(cov) + 1e-8 * np.eye(len(mu))            # tiny ridge for stability
    return _solve(lambda w: w @ c @ w, len(mu), max_w)


def max_sharpe(mu, cov, max_w=0.3, rf_daily=0.0):
    c = np.asarray(cov) + 1e-8 * np.eye(len(mu))
    mu = np.asarray(mu)

    def neg_sharpe(w):
        v = np.sqrt(w @ c @ w)
        return -(w @ mu - rf_daily) / v if v > 0 else 1e6
    return _solve(neg_sharpe, len(mu), max_w)


STRATEGIES = {"equal_weight": equal_weight, "min_variance": min_variance, "max_sharpe": max_sharpe}
