# NSE Market Risk Dashboard

[![Live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nse-risk-dashboard.streamlit.app/)
![tests](https://github.com/thandav27/nse-risk-dashboard/actions/workflows/tests.yml/badge.svg)

**▶ Live app: [nse-risk-dashboard.streamlit.app](https://nse-risk-dashboard.streamlit.app/)**

**Value-at-Risk, drawdowns, volatility and stress tests for Indian equity indices and
portfolios — with a backtest that checks whether the risk model actually works.**

Built with Python, Streamlit and Plotly on end-of-day NSE data (Oct 2024 – Dec 2026,
9 equity indices + India VIX). Part of a series on Indian market data; it can also read the
split- and bonus-adjusted stock prices produced by
[nse-ca-pipeline](https://github.com/thandav27/nse-ca-pipeline).

![Overview](docs/overview.png)

## What's inside

| Tab | What it shows |
|---|---|
| **Market overview** | rebased performance, drawdown from peak, India VIX (expected volatility) vs realised volatility |
| **Value-at-Risk & backtest** | historical, Normal, Cornish-Fisher and EWMA VaR; expected shortfall; a rolling out-of-sample backtest with Kupiec and Christoffersen tests; all models compared on every series |
| **Portfolio risk** | build a portfolio from indices; weight vs share of risk (Euler decomposition); correlation matrix; rolling correlation with the benchmark |
| **Stress tests** | the deepest drawdowns, detected from the data, replayed on your portfolio; the ten worst days |

## Findings

**1. The textbook VaR models fail on Nifty 50.** Over 294 out-of-sample days:

| Nifty 50, 95% VaR | Breaches | Expected | Kupiec p | Verdict |
|---|---|---|---|---|
| Historical (250-day) | 23 | 14.7 | 0.039 | rejected: too many breaches |
| Normal (250-day) | 22 | 14.7 | 0.068 | rate OK, but breaches **cluster** (independence p = 0.018) |
| **EWMA (RiskMetrics, λ = 0.94)** | 19 | 14.7 | 0.27 | not rejected |

Volatility moves between calm and turbulent periods. A 250-day window adapts too slowly, so
breaches pile up in turbulent periods. EWMA weights recent days more and adapts within days.

**When the model is wrong matters as much as how often.** Counting breaches (23 vs 19) understates
the difference between the models:

| Nifty 50, 95% VaR | Breaches | Longest run | Most in 20 days | Loss beyond VaR |
|---|---|---|---|---|
| Historical | 23 | **3 days** | **11** (to 30 Mar 2026) | 11.8% |
| EWMA | 19 | 1 day | 6 | 7.2% |

Almost half of historical VaR's breaches fell in a single month: it was late exactly when losses
piled up. If breaches were independent at the target 5% rate, the busiest 20-day window would hold
at most 5 in 95% of simulated 294-day samples, and 11 never occurred in 20,000 simulations. EWMA's 6
is borderline (about 2% of samples), so it clusters a little, but much less. The dashboard shows
these measures for every model and index. *(Suggested by a reader of the LinkedIn post.)*

**2. No model passes everywhere.** EWMA fixes Nifty 50 but performs *worse* than the simple
models on Smallcap 100 (it overreacts to short bursts), and at 99% **every** model fails on
Nifty Bank (9–12 breaches vs ~3 expected): its extreme days are fatter-tailed than any of
these models assume. The dashboard shows this comparison for every series instead of
picking a winner.

**Why does every model fail on Nifty Bank at 99%?** In calm months the six largest banks barely
moved together (average correlation 0.19); in the March 2026 sell-off that jumped to 0.81, and
Nifty Bank's volatility quadrupled. The models had learned from the calm months. Full analysis:
[analysis/README.md](analysis/README.md).

![VaR backtest](docs/var_backtest.png)

**3. Weight is not risk.** In a 40/20/20/20 portfolio of Nifty 50, Bank, IT and Midcap 100,
Nifty IT is 20% of the money but 24% of the risk.

**4. Diversification changes over time.** Nifty IT's 60-day correlation with Nifty 50
fell from ~0.75 to ~0.35 during 2026. IT was the worst performer in the 2026 drawdown
(−27.6% peak to trough), yet it moved increasingly independently of the market.

![Portfolio risk](docs/portfolio.png)

**5. Stress episodes differ.** In the Oct 2024 – Mar 2025 drawdown, Midcap 100 fell the most
(−19.3%); in the Jan – Oct 2026 drawdown, it fell only −5.7% while IT fell −27.6%. The sample
portfolio lost −12.6% and −14.7% respectively.

![Stress tests](docs/stress.png)

## Methods

- **Historical VaR:** empirical quantile of past returns. **Normal VaR:** −(μ + zσ).
  **Cornish-Fisher:** Normal VaR corrected for skew and excess kurtosis.
  **EWMA:** zσₜ with σₜ² = λσₜ₋₁² + (1−λ)rₜ₋₁², λ = 0.94.
- **Expected shortfall:** average loss on days worse than VaR.
- **Backtest:** each day's VaR uses only earlier data (tested for look-ahead).
  *Kupiec POF* tests the breach rate; *Christoffersen* tests whether breaches cluster.
- **Risk contribution:** wᵢ(Σw)ᵢ / σₚ; contributions sum exactly to portfolio volatility.
- **Stress episodes:** non-overlapping peak → trough → recovery drawdowns of a reference index.

## Limitations

- About 2.2 years of index data: one full cycle of calm and stress, and ~300 backtest days.
  The tests can't detect small differences between models, so a pass is not proof.
  `scripts/refresh_indices.py` can backfill a longer history from NSE.
- Price returns only (dividends excluded); portfolios rebalance daily to fixed weights.
- 10-day VaR uses square-root-of-time scaling, which understates risk when volatility clusters.

## Run it

```bash
git clone https://github.com/thandav27/nse-risk-dashboard
cd nse-risk-dashboard
pip install -r requirements.txt
streamlit run app.py
pytest -q                                   # 27 tests
python scripts/refresh_indices.py           # update data from NSE (run locally)
```

To analyse stocks: run [nse-ca-pipeline](https://github.com/thandav27/nse-ca-pipeline), then
choose **My stocks** in the sidebar and upload its `adjusted_prices.csv`.

## Project layout

```
app.py                  Streamlit app
nse_risk/metrics.py     returns, volatility, drawdowns, VaR / ES
nse_risk/backtest.py    rolling VaR, Kupiec and Christoffersen tests, breach clustering
nse_risk/portfolio.py   portfolio returns, risk contributions, diversification ratio
nse_risk/stress.py      drawdown-episode replays, worst days
nse_risk/data.py        data loading (bundled snapshot or nse-ca-pipeline output)
scripts/                data refresh from NSE
analysis/               deeper dives, e.g. why VaR fails on Nifty Bank
tests/                  27 tests: known-answer checks + checks on the real data
```

Data was pulled from NSE via Claude and an NSE market-data MCP server, and frozen into
`data/indices.csv` so the app and tests run offline and reproducibly.

*For education and research only. Not investment advice.*
