"""Risk metrics on daily return series.

Conventions used everywhere in this package:
  * returns are simple daily returns (P_t / P_{t-1} - 1) unless stated otherwise
  * VaR and Expected Shortfall are reported as POSITIVE numbers meaning a loss,
    e.g. VaR 95% = 0.021 -> "on 95% of days the loss is no worse than 2.1%"
  * annualisation uses 252 trading days
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


# ---------------------------------------------------------------- returns & vol

def simple_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    return prices.pct_change().iloc[1:]


def annualised_vol(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def rolling_vol(returns: pd.Series | pd.DataFrame, window: int = 20):
    """Annualised rolling volatility."""
    return returns.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS)


def ewma_vol(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics exponentially weighted volatility (annualised).
    Reacts faster than a rolling window after a shock."""
    var = returns.pow(2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var * TRADING_DAYS)


# ---------------------------------------------------------------- drawdowns

def drawdown(prices: pd.Series) -> pd.Series:
    """Fall from the running peak, as a negative fraction (0 at new highs)."""
    return prices / prices.cummax() - 1


@dataclass
class Episode:
    peak: pd.Timestamp
    trough: pd.Timestamp
    recovery: pd.Timestamp | None  # None = not yet recovered
    depth: float                   # negative fraction

    @property
    def days_to_trough(self) -> int:
        return int((self.trough - self.peak).days)


def drawdown_episodes(prices: pd.Series, top: int = 5, min_depth: float = 0.05) -> list[Episode]:
    """Non-overlapping peak -> trough -> recovery episodes, deepest first."""
    dd = drawdown(prices)
    episodes, in_dd, start = [], False, None
    for date, value in dd.items():
        if value < 0 and not in_dd:
            in_dd, start = True, dd.index[dd.index.get_loc(date) - 1]
        elif value == 0 and in_dd:
            seg = dd.loc[start:date]
            episodes.append(Episode(start, seg.idxmin(), date, float(seg.min())))
            in_dd = False
    if in_dd:
        seg = dd.loc[start:]
        episodes.append(Episode(start, seg.idxmin(), None, float(seg.min())))
    episodes = [e for e in episodes if e.depth <= -min_depth]
    return sorted(episodes, key=lambda e: e.depth)[:top]


# ---------------------------------------------------------------- VaR / ES

def historical_var(returns: pd.Series, level: float = 0.95) -> float:
    """Loss not exceeded on `level` of past days (empirical quantile)."""
    return float(-np.quantile(returns.dropna(), 1 - level))


def historical_es(returns: pd.Series, level: float = 0.95) -> float:
    """Average loss on the days worse than VaR (a.k.a. CVaR)."""
    r = returns.dropna()
    cutoff = np.quantile(r, 1 - level)
    return float(-r[r <= cutoff].mean())


def parametric_var(returns: pd.Series, level: float = 0.95) -> float:
    """Normal-distribution VaR: -(mu + z * sigma)."""
    mu, sigma = returns.mean(), returns.std(ddof=1)
    return float(-(mu + stats.norm.ppf(1 - level) * sigma))


def parametric_es(returns: pd.Series, level: float = 0.95) -> float:
    mu, sigma = returns.mean(), returns.std(ddof=1)
    z = stats.norm.ppf(1 - level)
    return float(-(mu - sigma * stats.norm.pdf(z) / (1 - level)))


def cornish_fisher_var(returns: pd.Series, level: float = 0.95) -> float:
    """Normal VaR corrected for skewness and fat tails (excess kurtosis)."""
    r = returns.dropna()
    mu, sigma = r.mean(), r.std(ddof=1)
    s, k = stats.skew(r), stats.kurtosis(r)  # k = excess kurtosis
    z = stats.norm.ppf(1 - level)
    z_cf = (z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24
            - (2 * z**3 - 5 * z) * s**2 / 36)
    return float(-(mu + z_cf * sigma))


def scale_to_horizon(one_day: float, days: int) -> float:
    """Square-root-of-time rule. Assumes independent, identically distributed
    returns, which real markets violate (volatility clusters), so treat
    multi-day figures as approximations."""
    return one_day * np.sqrt(days)


def risk_table(returns: pd.Series, level: float = 0.95) -> pd.DataFrame:
    return pd.DataFrame({
        "VaR": [historical_var(returns, level), parametric_var(returns, level),
                cornish_fisher_var(returns, level)],
        "Expected shortfall": [historical_es(returns, level), parametric_es(returns, level), np.nan],
    }, index=["Historical", "Normal (parametric)", "Cornish-Fisher"])


def summary_stats(prices: pd.Series) -> dict:
    r = simple_returns(prices)
    n_years = len(r) / TRADING_DAYS
    total = prices.iloc[-1] / prices.iloc[0] - 1
    cagr = (1 + total) ** (1 / n_years) - 1 if n_years > 0 else np.nan
    vol = annualised_vol(r)
    return {
        "total_return": float(total),
        "cagr": float(cagr),
        "ann_vol": vol,
        "return_per_vol": float(cagr / vol) if vol else np.nan,
        "max_drawdown": float(drawdown(prices).min()),
        "worst_day": float(r.min()),
        "worst_day_date": r.idxmin(),
        "skew": float(stats.skew(r)),
        "excess_kurtosis": float(stats.kurtosis(r)),
    }
