"""Streamlit UI for the Portfolio Optimization Suite.

    streamlit run app.py

Five panels: data & covariance, the efficient frontier, Hierarchical Risk
Parity, Black-Litterman views, and a walk-forward bake-off of every allocator.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import linkage

from portfolio.backtest import METHODS, walk_forward
from portfolio.blacklitterman import absolute_views, black_litterman, market_weights
from portfolio.covariance import cov_to_corr, ledoit_wolf_cov, mean_returns, sample_cov
from portfolio.data import DEFAULT_ASSETS, make_synthetic_returns, load_yfinance_returns
from portfolio.hrp import hrp_weights, inverse_variance_weights
from portfolio.metrics import stats_table
from portfolio.optimize import (efficient_frontier, max_sharpe, min_variance,
                                portfolio_performance, random_portfolios)

st.set_page_config(page_title="Portfolio Optimizer", page_icon="📈", layout="wide")
st.title("📈 Portfolio Optimization Suite")
st.caption("Mean-variance, Hierarchical Risk Parity, and Black-Litterman on one "
           "covariance layer — with a walk-forward bake-off that asks if any of "
           "them beat equal-weight out-of-sample. Educational, not advice.")


with st.sidebar:
    st.header("Data")
    source = st.radio("Source", ["Demo (synthetic)", "Yahoo Finance"], index=0)
    if source == "Yahoo Finance":
        tickers = st.text_input("Tickers", "SPY TLT GLD QQQ EFA HYG VNQ")
        period = st.selectbox("History", ["2y", "5y", "10y"], index=1)
    else:
        n_assets = st.slider("Assets", 4, 8, 8)
        n_days = st.slider("Days of history", 400, 1500, 900, step=50)
        seed = st.number_input("Random seed", 0, 9999, 7)

    st.header("Settings")
    estimator = st.radio("Covariance", ["Ledoit-Wolf shrinkage", "Sample"], index=0)
    allow_short = st.checkbox("Allow short positions", value=False)
    rf = st.number_input("Risk-free rate", 0.0, 0.10, 0.02, step=0.005, format="%.3f")

    build = st.button("▶ Build", type="primary", use_container_width=True)


@st.cache_data(show_spinner=False)
def _load(source, **kw):
    if source == "Yahoo Finance":
        return load_yfinance_returns(kw["tickers"], period=kw["period"]), None
    r, caps = make_synthetic_returns(
        assets=DEFAULT_ASSETS[:kw["n_assets"]],
        n_days=kw["n_days"], seed=kw["seed"])
    return r, caps


if not build:
    st.info("Choose data in the sidebar and click **Build**. The demo runs fully "
            "offline.")
    st.stop()

try:
    if source == "Yahoo Finance":
        returns, caps = _load(source, tickers=tickers, period=period)
    else:
        returns, caps = _load(source, n_assets=n_assets, n_days=n_days, seed=seed)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load data: {exc}")
    st.stop()

assets = list(returns.columns)
mu = mean_returns(returns)
if estimator == "Sample":
    cov, shrink = sample_cov(returns), None
else:
    cov, shrink = ledoit_wolf_cov(returns)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Assets", f"{len(assets)}")
c2.metric("History", f"{len(returns)} days")
c3.metric("Best ann. return", f"{mu.max():.1%}", assets[int(mu.values.argmax())])
c4.metric("Shrinkage", "—" if shrink is None else f"{shrink:.2f}")

tab_data, tab_ef, tab_hrp, tab_bl, tab_bake = st.tabs(
    ["🧮 Data & covariance", "🎯 Efficient frontier", "🌿 HRP",
     "🧠 Black-Litterman", "🏁 Bake-off"])


# --------------------------------------------------------------------------- #
# 1) Data & covariance
# --------------------------------------------------------------------------- #
with tab_data:
    corr = cov_to_corr(cov)
    hm = go.Figure(go.Heatmap(z=corr.values, x=assets, y=assets, zmin=-1, zmax=1,
                              colorscale="RdBu", reversescale=True,
                              colorbar=dict(title="corr")))
    hm.update_layout(height=480, title="Asset correlation")
    st.plotly_chart(hm, use_container_width=True)

    prof = pd.DataFrame({"Ann. return": mu, "Ann. vol": np.sqrt(np.diag(cov.values))})
    prof["Return/Vol"] = prof["Ann. return"] / prof["Ann. vol"]
    st.dataframe(prof.style.format("{:.3f}"), use_container_width=True)
    st.caption("Ledoit-Wolf shrinkage pulls the noisy sample covariance toward a "
               "structured target — it's what keeps mean-variance weights from "
               "blowing up. Flip to **Sample** in the sidebar to see the difference.")


# --------------------------------------------------------------------------- #
# 2) Efficient frontier
# --------------------------------------------------------------------------- #
with tab_ef:
    w_ms = max_sharpe(mu, cov, rf=rf, allow_short=allow_short)
    w_mv = min_variance(cov, allow_short=allow_short)
    ef = efficient_frontier(mu, cov, allow_short=allow_short)
    cloud = random_portfolios(mu, cov, allow_short=allow_short)

    r_ms, v_ms, s_ms = portfolio_performance(w_ms, mu, cov, rf)
    r_mv, v_mv, s_mv = portfolio_performance(w_mv, mu, cov, rf)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cloud["vol"], y=cloud["ret"], mode="markers",
                             marker=dict(size=4, color=cloud["sharpe"],
                                         colorscale="Viridis", opacity=0.45,
                                         colorbar=dict(title="Sharpe")),
                             name="random", hoverinfo="skip"))
    if not ef.empty:
        fig.add_trace(go.Scatter(x=ef["vol"], y=ef["ret"], mode="lines",
                                 line=dict(color="#222", width=2), name="frontier"))
    fig.add_trace(go.Scatter(x=[v_ms], y=[r_ms], mode="markers", name="Max Sharpe",
                             marker=dict(color="#E74C3C", size=14, symbol="star")))
    fig.add_trace(go.Scatter(x=[v_mv], y=[r_mv], mode="markers", name="Min Variance",
                             marker=dict(color="#2E86DE", size=13, symbol="diamond")))
    fig.update_layout(height=520, xaxis_title="annualized volatility",
                      yaxis_title="annualized return", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    a.metric("Max-Sharpe portfolio", f"Sharpe {s_ms:.2f}", f"{r_ms:.1%} ret / {v_ms:.1%} vol")
    b.metric("Min-Variance portfolio", f"vol {v_mv:.1%}", f"Sharpe {s_mv:.2f}")

    pick = st.radio("Show weights for", ["Max Sharpe", "Min Variance"], horizontal=True)
    w = w_ms if pick == "Max Sharpe" else w_mv
    wbar = go.Figure(go.Bar(x=w.index, y=w.values, marker_color="#2E86DE"))
    wbar.update_layout(height=320, yaxis_title="weight", title=f"{pick} weights")
    st.plotly_chart(wbar, use_container_width=True)


# --------------------------------------------------------------------------- #
# 3) HRP
# --------------------------------------------------------------------------- #
with tab_hrp:
    w_hrp, _ = hrp_weights(cov)
    w_ivp = inverse_variance_weights(cov)
    w_mv2 = min_variance(cov, allow_short=allow_short)

    corr = cov_to_corr(cov)
    try:
        dend = ff.create_dendrogram(
            corr.values, labels=assets,
            linkagefun=lambda d: linkage(d, method="single"))
        dend.update_layout(height=340, title="Asset clustering (HRP groups these)")
        st.plotly_chart(dend, use_container_width=True)
    except Exception:  # noqa: BLE001
        st.info("Dendrogram needs ≥3 assets.")

    comp = pd.DataFrame({"HRP": w_hrp, "Inverse-Variance": w_ivp,
                         "Min-Variance": w_mv2}).reindex(assets)
    cbar = go.Figure()
    for col, color in zip(comp.columns, ["#27AE60", "#F39C12", "#2E86DE"]):
        cbar.add_trace(go.Bar(x=comp.index, y=comp[col], name=col, marker_color=color))
    cbar.update_layout(height=380, barmode="group", yaxis_title="weight",
                       legend=dict(orientation="h"))
    st.plotly_chart(cbar, use_container_width=True)
    st.caption("HRP allocates risk down a cluster tree instead of inverting the "
               "covariance, so it avoids the concentrated, unstable bets MVO can "
               "produce — usually the steadier choice out-of-sample.")


# --------------------------------------------------------------------------- #
# 4) Black-Litterman
# --------------------------------------------------------------------------- #
with tab_bl:
    if caps is None:
        caps_used = pd.Series(1.0, index=assets)   # no caps for live tickers
        st.caption("No market caps for live tickers — using equal market weights "
                   "as the equilibrium prior.")
    else:
        caps_used = caps
    w_mkt = market_weights(caps_used)

    st.write("Set **absolute views** on annual returns (leave blank to skip an "
             "asset). Black-Litterman blends these with the market-implied prior.")
    view_df = pd.DataFrame({"asset": assets, "view_return_%": [np.nan] * len(assets)})
    edited = st.data_editor(view_df, hide_index=True, use_container_width=True,
                            disabled=["asset"])
    views = {row["asset"]: row["view_return_%"] / 100.0
             for _, row in edited.iterrows() if pd.notna(row["view_return_%"])}

    P, Q = absolute_views(views, assets)
    post, prior = black_litterman(cov, w_mkt, P, Q)

    rdf = pd.DataFrame({"Prior (implied)": prior, "Posterior (with views)": post})
    rfig = go.Figure()
    rfig.add_trace(go.Bar(x=rdf.index, y=rdf["Prior (implied)"], name="prior",
                          marker_color="#95A5A6"))
    rfig.add_trace(go.Bar(x=rdf.index, y=rdf["Posterior (with views)"],
                          name="posterior", marker_color="#8E44AD"))
    rfig.update_layout(height=360, barmode="group", yaxis_title="annual return",
                       legend=dict(orientation="h"), title="Expected returns")
    st.plotly_chart(rfig, use_container_width=True)

    w_bl = max_sharpe(post, cov, rf=rf, allow_short=allow_short)
    wbar = go.Figure(go.Bar(x=w_bl.index, y=w_bl.values, marker_color="#8E44AD"))
    wbar.update_layout(height=320, yaxis_title="weight",
                       title="Black-Litterman optimal weights")
    st.plotly_chart(wbar, use_container_width=True)
    if not views:
        st.info("With no views, the posterior equals the market-implied prior — "
                "add a view above to see it shift.")


# --------------------------------------------------------------------------- #
# 5) Walk-forward bake-off
# --------------------------------------------------------------------------- #
with tab_bake:
    st.write("Each rebalance, weights are estimated on a **trailing window only** "
             "(no lookahead) and held through the next period, net of turnover "
             "cost. The honest question: does any optimizer beat equal-weight?")
    cc = st.columns(3)
    lookback = cc[0].slider("Lookback (days)", 60, 500, 252, step=10)
    rebalance = cc[1].slider("Rebalance every (days)", 5, 63, 21)
    cost_bps = cc[2].slider("Turnover cost (bps)", 0.0, 25.0, 5.0, step=1.0)

    if st.button("Run bake-off", type="primary"):
        with st.spinner("Running walk-forward for every allocator…"):
            try:
                curves = walk_forward(returns, methods=METHODS, lookback=lookback,
                                      rebalance=rebalance, cost_bps=cost_bps)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
        eq = go.Figure()
        for name, curve in curves.items():
            eq.add_trace(go.Scatter(x=curve.index, y=curve.values, name=name,
                                    mode="lines"))
        eq.update_layout(height=460, yaxis_title="equity (×, $1 start)",
                         legend=dict(orientation="h"))
        st.plotly_chart(eq, use_container_width=True)

        table = stats_table(curves).sort_values("Sharpe", ascending=False)
        show = table.copy()
        for c in ["CAGR", "Vol", "MaxDD"]:
            show[c] = (show[c] * 100).round(1).astype(str) + "%"
        show["Sharpe"] = show["Sharpe"].round(2)
        st.dataframe(show, use_container_width=True)
        st.caption("On stationary synthetic data, MVO can win because expected "
                   "returns are genuinely estimable. Switch to **Yahoo Finance** "
                   "and the picture usually flips — that's exactly what this test "
                   "is for.")


st.divider()
st.caption("Ledoit-Wolf shrinkage · SLSQP mean-variance · López de Prado HRP · "
           "Black-Litterman · walk-forward bake-off. Educational, not advice.")
