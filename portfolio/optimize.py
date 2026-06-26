"""Mean-variance optimization: min-variance, max-Sharpe, and the efficient
frontier, with a long-only (or long/short) constraint.

We solve with SciPy's SLSQP rather than a dedicated convex solver to keep the
dependency list light — the problems here are small and well-behaved. ``mu`` and
``Sigma`` are annualized (see ``covariance``); weights sum to 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _as_arrays(mu, Sigma):
    assets = list(Sigma.index)
    mu_v = None if mu is None else np.asarray(mu.reindex(assets), float)
    S = np.asarray(Sigma.loc[assets, assets], float)
    return assets, mu_v, S


def _bounds(n, allow_short):
    return [(-1.0, 1.0)] * n if allow_short else [(0.0, 1.0)] * n


def portfolio_performance(weights, mu, Sigma, rf=0.0):
    """Return (annual return, annual vol, Sharpe) for a weight vector."""
    assets, mu_v, S = _as_arrays(mu, Sigma)
    w = np.asarray(weights.reindex(assets) if isinstance(weights, pd.Series)
                   else weights, float)
    ret = float(w @ mu_v)
    vol = float(np.sqrt(w @ S @ w))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def min_variance(Sigma, allow_short=False):
    assets, _, S = _as_arrays(None, Sigma)
    n = len(assets)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    res = minimize(lambda w: w @ S @ w, np.repeat(1.0 / n, n), method="SLSQP",
                   bounds=_bounds(n, allow_short), constraints=cons)
    return pd.Series(res.x, index=assets)


def max_sharpe(mu, Sigma, rf=0.0, allow_short=False):
    assets, mu_v, S = _as_arrays(mu, Sigma)
    n = len(assets)

    def neg_sharpe(w):
        ret = w @ mu_v
        vol = np.sqrt(w @ S @ w)
        return -(ret - rf) / vol if vol > 0 else 1e6

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    res = minimize(neg_sharpe, np.repeat(1.0 / n, n), method="SLSQP",
                   bounds=_bounds(n, allow_short), constraints=cons)
    return pd.Series(res.x, index=assets)


def _min_variance_for_target(mu_v, S, target, bounds):
    n = len(mu_v)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0},
            {"type": "eq", "fun": lambda w, t=target: w @ mu_v - t}]
    res = minimize(lambda w: w @ S @ w, np.repeat(1.0 / n, n), method="SLSQP",
                   bounds=bounds, constraints=cons)
    return res


def efficient_frontier(mu, Sigma, n_points=40, allow_short=False):
    """Sample the frontier between the min and max achievable return.

    Returns a DataFrame with columns ret, vol, sharpe and one weight column per
    asset, for the portfolios that solved cleanly.
    """
    assets, mu_v, S = _as_arrays(mu, Sigma)
    bounds = _bounds(len(assets), allow_short)
    lo, hi = (mu_v.min(), mu_v.max()) if not allow_short else (mu_v.min() * 1.2, mu_v.max() * 1.2)
    rows = []
    for t in np.linspace(lo, hi, n_points):
        res = _min_variance_for_target(mu_v, S, t, bounds)
        if not res.success:
            continue
        w = res.x
        rows.append({"ret": float(w @ mu_v), "vol": float(np.sqrt(w @ S @ w)),
                     **{a: wi for a, wi in zip(assets, w)}})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["sharpe"] = df["ret"] / df["vol"]
    return df


def random_portfolios(mu, Sigma, n=3000, allow_short=False, seed=0):
    """A cloud of random long-only portfolios for the frontier scatter plot."""
    assets, mu_v, S = _as_arrays(mu, Sigma)
    rng = np.random.default_rng(seed)
    k = len(assets)
    if allow_short:
        W = rng.normal(0, 1, (n, k))
    else:
        W = rng.random((n, k))
    W = W / W.sum(axis=1, keepdims=True)
    rets = W @ mu_v
    vols = np.sqrt(np.einsum("ij,jk,ik->i", W, S, W))
    return pd.DataFrame({"ret": rets, "vol": vols, "sharpe": rets / vols})
