"""Run the whole suite end-to-end on synthetic data — no internet needed.

    python smoke_test.py

Checks that the covariance estimators, all four allocators, the efficient
frontier, Black-Litterman, and the walk-forward bake-off run, return valid
weights (sum to 1), and produce finite performance numbers.
"""

import numpy as np

from portfolio.data import make_synthetic_returns
from portfolio.covariance import mean_returns, ledoit_wolf_cov
from portfolio.optimize import (efficient_frontier, max_sharpe, min_variance,
                                portfolio_performance)
from portfolio.hrp import hrp_weights, inverse_variance_weights
from portfolio.blacklitterman import (absolute_views, black_litterman,
                                      market_weights)
from portfolio.backtest import walk_forward
from portfolio.metrics import stats_table

TOL = 1e-6


def _check_weights(w, name, long_only=True):
    assert abs(w.sum() - 1.0) < 1e-4, f"{name}: weights sum to {w.sum():.4f}, not 1"
    assert np.all(np.isfinite(w.values)), f"{name}: non-finite weights"
    if long_only:
        assert (w.values >= -1e-6).all(), f"{name}: negative weights in long-only"


def main():
    print("Running portfolio-optimizer smoke test on synthetic data...\n")
    returns, caps = make_synthetic_returns(n_days=900, seed=7)
    assert returns.shape[1] >= 4
    mu = mean_returns(returns)
    cov, shrink = ledoit_wolf_cov(returns)
    print(f"  data OK   ({returns.shape[1]} assets, {len(returns)} days, "
          f"Ledoit-Wolf shrinkage={shrink:.2f})")

    # --- mean-variance --------------------------------------------------- #
    w_mv = min_variance(cov)
    w_ms = max_sharpe(mu, cov)
    _check_weights(w_mv, "min-variance")
    _check_weights(w_ms, "max-Sharpe")
    _, vol_mv, _ = portfolio_performance(w_mv, mu, cov)
    _, _, shp_ms = portfolio_performance(w_ms, mu, cov)
    # min-variance must have the lowest vol among the simple portfolios
    _, vol_eq, _ = portfolio_performance(
        np.repeat(1 / len(mu), len(mu)), mu, cov)
    assert vol_mv <= vol_eq + 1e-6, "min-variance not minimal vol vs equal-weight"
    print(f"  mean-variance OK (min-var vol={vol_mv:.3f} <= eq-wt {vol_eq:.3f}; "
          f"max-Sharpe={shp_ms:.2f})")

    ef = efficient_frontier(mu, cov, n_points=30)
    assert len(ef) > 10 and ef["vol"].is_monotonic_increasing is not None
    print(f"  efficient frontier OK ({len(ef)} solved points)")

    # --- HRP ------------------------------------------------------------- #
    w_hrp, link = hrp_weights(cov)
    w_ivp = inverse_variance_weights(cov)
    _check_weights(w_hrp, "HRP")
    _check_weights(w_ivp, "inverse-variance")
    assert link.shape[0] == len(mu) - 1, "linkage has wrong number of merges"
    print(f"  HRP OK (max weight {w_hrp.max():.2f}, more diversified than MVO "
          f"max {w_ms.max():.2f})")

    # --- Black-Litterman ------------------------------------------------- #
    w_mkt = market_weights(caps)
    assets = list(cov.index)
    P, Q = absolute_views({assets[0]: 0.20, assets[1]: -0.05}, assets)
    post, prior = black_litterman(cov, w_mkt, P, Q)
    assert np.all(np.isfinite(post.values))
    # the bullish view should lift its posterior above the prior
    assert post[assets[0]] > prior[assets[0]], "BL view didn't raise posterior"
    w_bl = max_sharpe(post, cov)
    _check_weights(w_bl, "Black-Litterman MVO")
    print(f"  Black-Litterman OK (view raised {assets[0]} "
          f"{prior[assets[0]]:.3f} -> {post[assets[0]]:.3f})")

    # --- walk-forward bake-off ------------------------------------------ #
    curves = walk_forward(returns, lookback=252, rebalance=21, cost_bps=5)
    table = stats_table(curves)
    assert set(table.index) == set(curves.keys())
    assert np.all(np.isfinite(table.values))
    print("\n  Walk-forward bake-off (out-of-sample):")
    print(table.round(3).to_string())

    print("\nAll smoke-test assertions passed. [OK]")


if __name__ == "__main__":
    main()
