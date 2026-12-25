"""Why does every VaR model fail on Nifty Bank at 99%?

Hypothesis (from a reader of the LinkedIn post): bank stocks fall together.
This script tests it on the six largest banks, Oct 2025 - Mar 2026.

Steps
  1. Adjust raw NSE prices for corporate actions with nse-ca-pipeline
     (Kotak's 5-for-1 split on 14 Jan 2026 otherwise looks like a -84% crash).
  2. Average pairwise correlation of daily returns, calm vs sell-off.
  3. Index volatility vs single-bank volatility in each period.
  4. Each index's volatility jump from calm to sell-off.
  5. What the banks did on Nifty Bank's 99% VaR breach days.
  6. Chart: rolling correlation and rolling volatility (two panels, one scale each).

Run:  pip install git+https://github.com/thandav27/nse-ca-pipeline
      python analysis/bank_correlation.py
Writes data/banks_adjusted.csv and docs/bank_correlation.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nse_risk import backtest, data, metrics  # noqa: E402

BANKS = ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK"]
CALM = ("2025-10-01", "2025-12-31")
SELL_OFF = ("2026-03-01", "2026-03-31")


def adjusted_bank_prices() -> pd.DataFrame:
    """Raw NSE closes -> split-adjusted closes, via nse-ca-pipeline."""
    try:
        from nse_ca import run, sources
    except ImportError:
        print("nse-ca-pipeline not installed; using the adjusted file shipped in data/.")
        return pd.read_csv(ROOT / "data/banks_adjusted.csv", index_col="date", parse_dates=True)
    raw = sources.load_prices_csv(ROOT / "data/banks_raw.csv")
    actions = sources.load_actions_csv(ROOT / "data/banks_corporate_actions.csv")
    res = run(raw, actions)
    print("Corporate-action findings:")
    print(res.findings[["symbol", "date", "status", "applied_factor"]].to_string(index=False))
    adj = res.adjusted.pivot(index="date", columns="symbol", values="adj_close")[BANKS]
    adj.to_csv(ROOT / "data/banks_adjusted.csv")
    return adj


def avg_pairwise_corr(returns: pd.DataFrame) -> float:
    c = returns.corr().to_numpy()
    return float(c[np.triu_indices_from(c, k=1)].mean())


def rolling_avg_corr(returns: pd.DataFrame, window: int = 20) -> pd.Series:
    out = {}
    for i in range(window, len(returns) + 1):
        sub = returns.iloc[i - window:i]
        out[sub.index[-1]] = avg_pairwise_corr(sub)
    return pd.Series(out)


def ann_vol(r: pd.Series) -> float:
    return float(r.std(ddof=1) * np.sqrt(252))


def main() -> dict:
    bank_px = adjusted_bank_prices()
    bank_r = bank_px.pct_change().iloc[1:]
    panel = data.close_panel(data.load_indices())
    panel.pop(data.VIX)
    idx_r = metrics.simple_returns(panel)

    results = {"periods": {}, "vol_jump": {}}
    periods = {"Oct-Dec 2025 (calm)": CALM, "Jan-Feb 2026": ("2026-01-01", "2026-02-28"),
               "Mar 2026 (sell-off)": SELL_OFF}
    print("\nPeriod                 avg corr  Nifty Bank vol  avg bank vol")
    for name, (a, b) in periods.items():
        br = bank_r.loc[a:b]
        row = {"avg_corr": avg_pairwise_corr(br),
               "index_vol": ann_vol(idx_r["Nifty Bank"].loc[a:b]),
               "avg_bank_vol": float(br.std(ddof=1).mean() * np.sqrt(252))}
        results["periods"][name] = row
        print(f"{name:22s} {row['avg_corr']:8.2f}  {row['index_vol']:14.0%}  {row['avg_bank_vol']:12.0%}")

    print("\nVolatility jump, calm -> sell-off")
    for n in ["Nifty Bank", "Nifty 50", "NIFTY Smallcap 100", "Nifty IT"]:
        calm, sell = ann_vol(idx_r[n].loc[slice(*CALM)]), ann_vol(idx_r[n].loc[slice(*SELL_OFF)])
        results["vol_jump"][n] = sell / calm
        print(f"{n:20s} {calm:5.0%} -> {sell:5.0%}  x{sell / calm:.1f}")

    breach_days = set()
    for m in ("historical", "parametric", "ewma"):
        b = backtest.backtest(idx_r["Nifty Bank"], 0.99, 250, m)
        breach_days |= set(b.hits[b.hits == 1].index)
    march = sorted(d for d in breach_days if d in bank_r.index and d.strftime("%Y-%m") == "2026-03")
    all_down = int(((bank_r.loc[march] < 0).all(axis=1)).sum())
    results["march_breach_days"], results["march_all_six_down"] = len(march), all_down
    print(f"\nMarch 2026 breach days: {len(march)}; all six banks fell on {all_down} of them")

    q1 = (1 + bank_r.loc["2026-01-01":"2026-03-31"]).prod() - 1
    results["q1_returns"] = q1.to_dict()
    print("\nJan-Mar 2026 returns (split-adjusted):")
    print(q1.sort_values().map(lambda v: f"{v:.1%}").to_string())

    _chart(bank_r, idx_r)
    return results


def _chart(bank_r: pd.DataFrame, idx_r: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    rc = rolling_avg_corr(bank_r, 20)
    vol = idx_r["Nifty Bank"].loc[bank_r.index[0]:bank_r.index[-1]].rolling(20).std() * np.sqrt(252) * 100
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True,
                                 gridspec_kw=dict(hspace=0.35))
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
        ax.axvspan(pd.Timestamp(SELL_OFF[0]), pd.Timestamp(SELL_OFF[1]), color="#dc3c3d", alpha=0.08, lw=0)
    a1.plot(rc.index, rc, color="#257de0", lw=2)
    a1.set_title("Average correlation between the six largest banks (20-day)", loc="left", fontsize=11)
    a1.set_ylim(-0.1, 1)
    a1.text(pd.Timestamp("2026-03-02"), 0.92, "Mar 2026 sell-off", color="#b42324", fontsize=9)
    a2.plot(vol.index, vol, color="#191919", lw=2)
    a2.set_title("Nifty Bank volatility (20-day, annualised %)", loc="left", fontsize=11)
    a2.xaxis.set_major_locator(mdates.MonthLocator())
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    fig.suptitle("When banks start moving together, the index loses its built-in diversification",
                 x=0.01, ha="left", fontsize=12, weight="bold")
    fig.savefig(ROOT / "docs/bank_correlation.png", dpi=160, bbox_inches="tight")
    print("\nSaved docs/bank_correlation.png")


if __name__ == "__main__":
    main()
