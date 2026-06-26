"""Expected returns and covariance estimation.

Everything is returned **annualized** (×252) so the optimizers and the efficient
frontier speak in per-year return/vol terms. Ledoit-Wolf shrinkage is offered
alongside the sample covariance because the sample matrix is notoriously noisy
for portfolio optimization — shrinkage is what makes MVO weights less unstable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def mean_returns(returns, periods=TRADING_DAYS):
    """Annualized mean return per asset."""
    return returns.mean() * periods


def sample_cov(returns, periods=TRADING_DAYS):
    """Annualized sample covariance matrix."""
    return returns.cov() * periods


def ledoit_wolf_cov(returns, periods=TRADING_DAYS):
    """Ledoit-Wolf shrunk covariance (annualized) and the shrinkage intensity."""
    lw = LedoitWolf().fit(returns.values)
    cov = pd.DataFrame(lw.covariance_ * periods,
                       index=returns.columns, columns=returns.columns)
    return cov, float(lw.shrinkage_)


def cov_to_corr(cov):
    """Correlation matrix from a covariance matrix."""
    d = np.sqrt(np.diag(cov.values))
    corr = cov.values / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return pd.DataFrame(corr, index=cov.index, columns=cov.columns)
