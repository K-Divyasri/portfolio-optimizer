"""Performance statistics for an equity curve."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def perf_stats(equity, periods=TRADING_DAYS):
    """CAGR, annualized vol, Sharpe, and max drawdown from an equity curve."""
    equity = equity.dropna()
    rets = equity.pct_change().dropna()
    if len(rets) < 2 or equity.iloc[0] <= 0:
        return {"CAGR": 0.0, "Vol": 0.0, "Sharpe": 0.0, "MaxDD": 0.0}
    years = len(equity) / periods
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0
    vol = rets.std() * np.sqrt(periods)
    sharpe = (rets.mean() / rets.std() * np.sqrt(periods)) if rets.std() > 0 else 0.0
    max_dd = (equity / equity.cummax() - 1.0).min()
    return {"CAGR": float(cagr), "Vol": float(vol),
            "Sharpe": float(sharpe), "MaxDD": float(max_dd)}


def stats_table(curves, periods=TRADING_DAYS):
    """A tidy DataFrame of perf_stats for {name: equity_curve}."""
    rows = {name: perf_stats(curve, periods) for name, curve in curves.items()}
    return pd.DataFrame(rows).T
