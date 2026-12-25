# Why every VaR model fails on Nifty Bank at 99%

At 99% confidence, all three VaR models failed their backtest on Nifty Bank (9–12 breaches
against ~3 expected). A reader of the LinkedIn post asked: *is that because bank stocks tend to
fall together?*

**Short answer: yes, but only during the sell-off, and that switch is what broke the models.**

![Bank correlation and volatility](../docs/bank_correlation.png)

## What the data shows

Six largest banks (HDFC Bank, ICICI Bank, SBI, Kotak Mahindra Bank, Axis Bank, IndusInd Bank),
daily returns on split-adjusted prices:

| Period | Avg pairwise correlation | Nifty Bank volatility | Avg single-bank volatility |
|---|---|---|---|
| Oct–Dec 2025 (calm) | **0.19** | 8% | 16% |
| Jan–Feb 2026 | 0.20 | 13% | 23% |
| Mar 2026 (sell-off) | **0.81** | **33%** | 34% |

1. **In calm times, diversification inside the index works.** Each bank was ~16% volatile on its
   own, but because they moved fairly independently, the index was only 8% volatile.
2. **In March 2026 the banks moved as one.** Correlation rose from 0.2 to 0.8, the index lost its
   built-in diversification and became as volatile as a single bank. On all 9 March breach days,
   all six banks fell.
3. **Nifty Bank's volatility jumped the most of any index:**

   | Index | Calm → sell-off | Jump |
   |---|---|---|
   | Nifty Bank | 8% → 33% | **×4.2** |
   | Nifty 50 | 8% → 26% | ×3.3 |
   | Nifty Smallcap 100 | 12% → 32% | ×2.6 |
   | Nifty IT | 16% → 22% | ×1.4 |

   An index of about a dozen similar banks has the least to fall back on when they start moving
   together.
4. **The models learned from the calm months.** The 250-day estimation window was dominated by
   low-correlation days, so the models assumed diversification that vanished exactly when it was
   needed. At 99%, where a model is judged on the rarest days, that hurts most.

The damage was uneven: from January to March 2026, HDFC Bank fell 26% and Kotak 20%, while SBI
ended flat (−0.3%).

## A data trap on the way

Kotak Mahindra Bank did a 5-for-1 split on 14 Jan 2026. In raw NSE data that looks like a **−84%
crash**, which would have dominated every correlation and volatility number here. The prices were
first run through [nse-ca-pipeline](https://github.com/thandav27/nse-ca-pipeline), which matched the
jump to the split (status `EXPLAINED`, factor 0.2) and adjusted the history.

The pipeline also flagged a probable missing session before 2 Feb 2026 (NSE's previous close
didn't match the last row in the data for four of the banks) and an unexplained 7.8σ move in SBI
on 9 Feb 2026. Neither changes the conclusion, but both are listed rather than hidden.

## Limitations

- Six banks, not every index member; one calm quarter and one sell-off month.
- A calm-period correlation of 0.19 is low compared with long-run norms for large Indian banks.
  It is what this data shows, and it is consistent across Oct–Dec and Jan–Feb.
- Correlation over 19 trading days is noisy; the 20-day rolling chart shows the rise is sustained,
  not a single-day artefact.

## Reproduce

```bash
pip install git+https://github.com/thandav27/nse-ca-pipeline   # optional: re-runs the adjustment
python analysis/bank_correlation.py
```

Inputs: `data/banks_raw.csv` (raw NSE closes), `data/banks_corporate_actions.csv`.
Outputs: `data/banks_adjusted.csv`, `docs/bank_correlation.png`. Without nse-ca-pipeline
installed, the script uses the adjusted file shipped in `data/`.

*Suggested by a reader of the LinkedIn post. For education and research only; not investment advice.*
