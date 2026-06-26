"""Hierarchical Risk Parity (López de Prado, 2016).

HRP sidesteps the unstable matrix inversion that plagues mean-variance by (1)
clustering assets on a correlation distance, (2) reordering the covariance so
similar assets sit together (quasi-diagonalization), and (3) splitting risk
top-down through the tree with inverse-variance weights. The result is more
robust out-of-sample than MVO — which the bake-off makes visible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .covariance import cov_to_corr


def correlation_distance(corr):
    """LdP distance: d = sqrt((1 - corr) / 2), a proper metric on correlations."""
    return np.sqrt(np.clip((1.0 - corr) / 2.0, 0.0, 1.0))


def _quasi_diag(link):
    """Order leaves so the linkage tree's clusters are contiguous."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    n_items = link[-1, 3]
    while sort_ix.max() >= n_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= n_items]
        i = df0.index
        j = df0.values - n_items
        sort_ix[i] = link[j, 0]
        df1 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df1]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return sort_ix.tolist()


def _cluster_var(cov, items):
    sub = cov.loc[items, items]
    ivp = 1.0 / np.diag(sub.values)
    ivp /= ivp.sum()
    return float(ivp @ sub.values @ ivp)


def _recursive_bisection(cov, sort_ix):
    w = pd.Series(1.0, index=sort_ix)
    clusters = [sort_ix]
    while clusters:
        clusters = [c[j:k] for c in clusters
                    for j, k in ((0, len(c) // 2), (len(c) // 2, len(c)))
                    if len(c) > 1]
        for i in range(0, len(clusters), 2):
            c0, c1 = clusters[i], clusters[i + 1]
            v0, v1 = _cluster_var(cov, c0), _cluster_var(cov, c1)
            alpha = 1.0 - v0 / (v0 + v1)
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
    return w


def hrp_weights(cov):
    """HRP allocation for an (annualized) covariance matrix.

    Returns (weights Series aligned to ``cov.index``, scipy linkage matrix for
    plotting a dendrogram).
    """
    corr = cov_to_corr(cov)
    dist = correlation_distance(corr)
    link = linkage(squareform(dist.values, checks=False), method="single")
    order = _quasi_diag(link)
    ordered_assets = [cov.index[i] for i in order]
    w = _recursive_bisection(cov, ordered_assets)
    return w.reindex(cov.index), link


def inverse_variance_weights(cov):
    """Naive risk parity: weight inversely to each asset's own variance."""
    ivp = 1.0 / np.diag(cov.values)
    ivp /= ivp.sum()
    return pd.Series(ivp, index=cov.index)
