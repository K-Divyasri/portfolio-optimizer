"""Black-Litterman: blend the market's equilibrium view with your own.

Instead of feeding raw historical means into the optimizer (which produces wild,
concentrated weights), Black-Litterman starts from the returns *implied* by the
market-cap portfolio and nudges them toward your views, weighted by confidence.
The posterior returns then go into a normal mean-variance optimization.

Notation: ``Sigma`` annualized covariance, ``w_mkt`` market-cap weights, ``P`` the
k×n view-picking matrix, ``Q`` the k view returns, ``delta`` risk aversion,
``tau`` the scaling on the prior covariance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def market_weights(market_caps):
    return market_caps / market_caps.sum()


def implied_equilibrium_returns(Sigma, w_mkt, delta=2.5):
    """Reverse-optimize the market portfolio into the returns it implies."""
    assets = list(Sigma.index)
    pi = delta * Sigma.loc[assets, assets].values @ np.asarray(w_mkt.reindex(assets))
    return pd.Series(pi, index=assets, name="implied_return")


def absolute_views(views, assets):
    """Build (P, Q) from a dict {asset: expected_annual_return}."""
    rows, q = [], []
    for asset, ret in views.items():
        if asset not in assets:
            continue
        row = np.zeros(len(assets))
        row[assets.index(asset)] = 1.0
        rows.append(row)
        q.append(ret)
    if not rows:
        return None, None
    return np.array(rows), np.array(q)


def black_litterman(Sigma, w_mkt, P, Q, delta=2.5, tau=0.05, omega=None):
    """Posterior expected returns. Returns (posterior Series, prior pi Series)."""
    assets = list(Sigma.index)
    S = Sigma.loc[assets, assets].values
    pi = implied_equilibrium_returns(Sigma, w_mkt, delta).values

    if P is None or len(P) == 0:
        return pd.Series(pi, index=assets), pd.Series(pi, index=assets)

    tau_S = tau * S
    if omega is None:
        omega = np.diag(np.diag(P @ tau_S @ P.T))

    inv_tau_S = np.linalg.inv(tau_S)
    inv_omega = np.linalg.inv(omega)
    A = np.linalg.inv(inv_tau_S + P.T @ inv_omega @ P)
    b = inv_tau_S @ pi + P.T @ inv_omega @ Q
    posterior = A @ b
    return pd.Series(posterior, index=assets), pd.Series(pi, index=assets)
