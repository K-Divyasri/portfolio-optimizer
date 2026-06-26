"""
Portfolio Optimization Suite.

Four classic allocators on one shared data + covariance layer, plus an honest
walk-forward bake-off that asks the only question that matters: do they beat
equal-weight out-of-sample?

* Mean-variance: min-variance, max-Sharpe, efficient frontier (``optimize``)
* Hierarchical Risk Parity, López de Prado (``hrp``)
* Black-Litterman equilibrium + views (``blacklitterman``)
* Ledoit-Wolf shrinkage covariance (``covariance``)

Public API
----------
    from portfolio.data import make_synthetic_returns, load_yfinance_returns
    from portfolio.covariance import mean_returns, sample_cov, ledoit_wolf_cov
    from portfolio.optimize import (min_variance, max_sharpe, efficient_frontier,
                                    portfolio_performance, random_portfolios)
    from portfolio.hrp import hrp_weights, inverse_variance_weights
    from portfolio.blacklitterman import black_litterman, market_weights, absolute_views
    from portfolio.backtest import walk_forward, METHODS
    from portfolio.metrics import perf_stats, stats_table
"""

from .data import make_synthetic_returns, load_yfinance_returns
from .covariance import mean_returns, sample_cov, ledoit_wolf_cov, cov_to_corr
from .optimize import (min_variance, max_sharpe, efficient_frontier,
                       portfolio_performance, random_portfolios)
from .hrp import hrp_weights, inverse_variance_weights
from .blacklitterman import black_litterman, market_weights, absolute_views
from .backtest import walk_forward, METHODS
from .metrics import perf_stats, stats_table

__all__ = [
    "make_synthetic_returns", "load_yfinance_returns",
    "mean_returns", "sample_cov", "ledoit_wolf_cov", "cov_to_corr",
    "min_variance", "max_sharpe", "efficient_frontier",
    "portfolio_performance", "random_portfolios",
    "hrp_weights", "inverse_variance_weights",
    "black_litterman", "market_weights", "absolute_views",
    "walk_forward", "METHODS", "perf_stats", "stats_table",
]
__version__ = "0.1.0"
