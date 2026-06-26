"""Walk-forward bake-off: do these allocators actually beat equal-weight
out-of-sample?

This is the honest part of the project. Each rebalance we estimate mean/covariance
on a *trailing* window only (no lookahead), set weights, hold them through the
next rebalance period, and charge a turnover cost. MVO often looks brilliant
in-sample and then loses to plain equal-weight live — HRP tends to be steadier.
The bake-off makes that visible instead of hiding it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .covariance import ledoit_wolf_cov, mean_returns
from .hrp import hrp_weights, inverse_variance_weights
from .optimize import max_sharpe, min_variance

METHODS = ["Equal-Weight", "Inverse-Variance", "Min-Variance",
           "Max-Sharpe (MVO)", "HRP"]


def weights_for(method, window):
    """Compute target weights for one method from a trailing return window."""
    assets = list(window.columns)
    if method == "Equal-Weight":
        return pd.Series(1.0 / len(assets), index=assets)

    cov, _ = ledoit_wolf_cov(window)
    if method == "Inverse-Variance":
        return inverse_variance_weights(cov)
    if method == "Min-Variance":
        return min_variance(cov)
    if method == "HRP":
        return hrp_weights(cov)[0]
    if method == "Max-Sharpe (MVO)":
        return max_sharpe(mean_returns(window), cov)
    raise ValueError(f"unknown method {method!r}")


def _run_one(returns, method, lookback, rebalance, cost_bps):
    assets = list(returns.columns)
    n = len(returns)
    w = None
    equity = 1.0
    idx, curve = [], []
    for t in range(lookback, n):
        if (t - lookback) % rebalance == 0:
            window = returns.iloc[t - lookback:t]      # past data only
            w_new = weights_for(method, window).reindex(assets).fillna(0.0)
            prev = (w.reindex(assets).fillna(0.0).values if w is not None
                    else np.zeros(len(assets)))
            turnover = np.abs(w_new.values - prev).sum()
            equity *= (1.0 - turnover * cost_bps / 1e4)
            w = w_new
        r = float(returns.iloc[t][assets].values @ w.values)   # earn day t
        equity *= (1.0 + r)
        idx.append(returns.index[t])
        curve.append(equity)
    return pd.Series(curve, index=idx, name=method)


def walk_forward(returns, methods=METHODS, lookback=252, rebalance=21,
                 cost_bps=5.0):
    """Run every method on the same out-of-sample path. Returns {name: equity}."""
    if len(returns) <= lookback + rebalance:
        raise ValueError("Not enough history for the chosen lookback/rebalance.")
    return {m: _run_one(returns, m, lookback, rebalance, cost_bps) for m in methods}
