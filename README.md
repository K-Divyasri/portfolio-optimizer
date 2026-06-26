# 📈 Portfolio Optimization Suite

Four classic allocators on one shared data + covariance layer — **mean-variance**
(efficient frontier, max-Sharpe, min-variance), **Hierarchical Risk Parity**,
**Black-Litterman** — plus a **walk-forward bake-off** that asks the only question
that matters: does any of them actually beat equal-weight out-of-sample?

> ⚠️ **Educational project, not financial advice.**

---

## Why this exists

Most portfolio-optimization demos draw a pretty efficient frontier and stop.
But classic mean-variance optimization (MVO) is famous for producing extreme,
unstable weights that look brilliant in-sample and fall apart live — it's an
error-maximizer when fed noisy expected returns. This project takes that problem
seriously:

- **Shrinkage by default.** Covariance is estimated with **Ledoit-Wolf**
  shrinkage, which is what stops MVO weights from blowing up.
- **A robust alternative.** **HRP** (López de Prado) allocates risk down a
  cluster tree instead of inverting the covariance — usually steadier OOS.
- **Views done right.** **Black-Litterman** blends your views with the
  market-implied equilibrium instead of trusting raw historical means.
- **An honest scorecard.** The **bake-off** rebalances each method on a trailing
  window only (no lookahead), charges turnover costs, and reports out-of-sample
  Sharpe / drawdown. Equal-weight is the benchmark to beat.

---

## What's inside

| Panel | What it shows |
|---|---|
| **Data & covariance** | Correlation heatmap, per-asset return/vol, Ledoit-Wolf shrinkage |
| **Efficient frontier** | Random-portfolio cloud + frontier, max-Sharpe & min-variance marked, weights |
| **HRP** | Asset-clustering dendrogram, HRP vs inverse-variance vs min-variance weights |
| **Black-Litterman** | Set absolute views → prior vs posterior returns → optimal weights |
| **Bake-off** | Walk-forward equity of every allocator + a stats table |

---

## Project structure

```
portfolio-optimizer/
├── app.py                  # Streamlit UI (the 5 panels above)
├── requirements.txt
├── smoke_test.py           # full pipeline on synthetic data — no internet needed
└── portfolio/              # the engine, no UI
    ├── data.py             # synthetic factor-model returns + Yahoo Finance loader
    ├── covariance.py       # mean returns, sample + Ledoit-Wolf covariance
    ├── optimize.py         # min-variance, max-Sharpe, efficient frontier (SLSQP)
    ├── hrp.py              # Hierarchical Risk Parity (López de Prado)
    ├── blacklitterman.py   # equilibrium prior + views → posterior returns
    ├── backtest.py         # walk-forward bake-off with turnover costs
    └── metrics.py          # CAGR / vol / Sharpe / max-drawdown
```

This mirrors the repo's house style: logic in a package, UI in `app.py`.

---

## Run it locally

```bash
cd portfolio-optimizer

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt

python smoke_test.py            # offline sanity check (no internet)
streamlit run app.py            # app at http://localhost:8501
```

Leave the source on **Demo (synthetic)** for a guaranteed first run, then switch
to **Yahoo Finance** and try a real mix like `SPY TLT GLD QQQ EFA HYG VNQ`.

---

## Use it from code

```python
from portfolio.data import make_synthetic_returns
from portfolio.covariance import mean_returns, ledoit_wolf_cov
from portfolio.optimize import max_sharpe, efficient_frontier
from portfolio.hrp import hrp_weights
from portfolio.backtest import walk_forward
from portfolio.metrics import stats_table

returns, caps = make_synthetic_returns()
mu = mean_returns(returns)
cov, shrink = ledoit_wolf_cov(returns)

print(max_sharpe(mu, cov))             # tangency weights
print(hrp_weights(cov)[0])             # HRP weights

curves = walk_forward(returns)         # out-of-sample bake-off
print(stats_table(curves).round(3))    # who beat equal-weight?
```

---

## A note on the synthetic demo

The demo data is generated from a stationary factor model, so expected returns
are *genuinely* estimable — which means MVO can win the bake-off there. That's
the opposite of the usual real-world result, and it's deliberate: switch to
**Yahoo Finance** and the picture typically flips toward HRP / equal-weight. The
bake-off is the tool for discovering *when* an optimizer helps, not a guarantee
that it does.

---

## Honest limitations

- No transaction-cost model beyond linear turnover bps; no market impact or taxes.
- Expected returns are the hard part — even Black-Litterman only reframes the
  guess. Treat the max-Sharpe weights with suspicion on real data.
- Long-only by default; the short toggle removes bounds but not borrow costs.
- HRP uses single-linkage on the correlation distance (the original recipe);
  other linkages and a min-variance allocation step are reasonable variants.
- Covariance is estimated on the full window per rebalance; a regime filter
  (see the repo's `regime-detector`) would adapt faster.

---

## Deploy

- **Streamlit Community Cloud** — free, no card. Point it at `app.py`.
- **Hugging Face Spaces** (Streamlit SDK) — free, no card.
- **Docker** — `Dockerfile` reads `$PORT`; works on Render / Fly / Railway.

No API keys required: runs on synthetic data, with Yahoo Finance as an optional
live source.

## License
MIT — do whatever you like, no warranty.
