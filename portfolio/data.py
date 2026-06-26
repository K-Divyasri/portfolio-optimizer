"""Return sources: a synthetic multi-asset factor model (offline) and a
multi-ticker Yahoo Finance loader.

Both return a DataFrame of **daily simple returns**, one column per asset, indexed
by date. The synthetic generator builds returns from a small factor structure so
the assets are genuinely *correlated* — that's what makes diversification and the
covariance estimators do something interesting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_ASSETS = ["Equity-A", "Equity-B", "Equity-C", "Cyclical-D",
                  "Defensive-E", "Bonds-F", "Gold-G", "Credit-H"]


def make_synthetic_returns(assets=DEFAULT_ASSETS, n_days=1000, n_factors=2,
                           seed=7):
    """Daily returns from ``returns = drift + loadings @ factors + idiosyncratic``.

    The first factor is a broad "market" all names load positively on; the rest
    add sector-style structure. Returns (returns_df, market_caps_series) — the
    caps feed Black-Litterman's equilibrium prior.
    """
    rng = np.random.default_rng(seed)
    n = len(assets)

    # factor returns: market factor + secondary factors
    factor_vol = np.array([0.010] + [0.006] * (n_factors - 1))
    factors = rng.normal(0.0, 1.0, (n_days, n_factors)) * factor_vol

    loadings = rng.uniform(0.3, 1.3, (n, n_factors))
    loadings[:, 0] = rng.uniform(0.6, 1.4, n)        # everyone has market beta
    # a couple of names are defensive: small/negative market beta
    loadings[-2:, 0] = rng.uniform(-0.2, 0.3, 2)

    idio = rng.normal(0.0, 1.0, (n_days, n)) * rng.uniform(0.004, 0.012, n)
    mu_annual = rng.uniform(0.03, 0.14, n)
    drift = mu_annual / 252.0

    rets = drift + factors @ loadings.T + idio
    dates = pd.bdate_range("2019-01-01", periods=n_days)
    returns = pd.DataFrame(rets, index=dates, columns=assets)
    returns.index.name = "date"

    caps = pd.Series(rng.uniform(5.0, 100.0, n), index=assets, name="market_cap")
    return returns, caps


def load_yfinance_returns(tickers, period="5y", interval="1d"):
    """Daily simple returns for a list of tickers from Yahoo Finance."""
    import yfinance as yf

    if isinstance(tickers, str):
        tickers = [t.strip().upper() for t in tickers.replace(",", " ").split()]
    raw = yf.download(tickers, period=period, interval=interval,
                      auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(tickers[0])
    raw = raw.dropna(how="all").dropna(axis=1, how="any")
    if raw.shape[1] < 2:
        raise ValueError("Need at least 2 tickers with overlapping history.")
    returns = raw.pct_change().dropna()
    returns.index.name = "date"
    return returns
