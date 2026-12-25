"""Does the VaR model actually work? Backtest it.

Each day, estimate VaR from the previous `window` days only (no look-ahead),
then check whether that day's loss exceeded it (a "breach"). A 95% VaR should
be breached on roughly 5% of days, and breaches should not bunch together.

Two standard tests (used by banks under the Basel framework):
  * Kupiec POF (proportion of failures): is the breach RATE right?
  * Christoffersen independence: are breaches independent, or do they cluster
    (one breach making the next more likely)?
Both return a p-value; p < 0.05 means "reject the model at 5%".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import metrics


def rolling_var(returns: pd.Series, level: float = 0.95, window: int = 250,
                method: str = "historical") -> pd.Series:
    """VaR forecast for each day using only the `window` days before it.

    method="ewma": RiskMetrics-style VaR, z * sigma where sigma is an
    exponentially weighted volatility (lambda 0.94). It adapts within days
    when volatility rises, where a 250-day window takes months."""
    if method == "ewma":
        z = -stats.norm.ppf(1 - level)
        daily_sigma = np.sqrt(returns.pow(2).ewm(alpha=0.06, adjust=False).mean())
        out = (z * daily_sigma).shift(1)
        return out.iloc[window:].dropna()  # same start date as the other methods
    fn = {"historical": metrics.historical_var,
          "parametric": metrics.parametric_var,
          "cornish_fisher": metrics.cornish_fisher_var}[method]
    out = returns.rolling(window).apply(lambda x: fn(pd.Series(x), level), raw=False)
    return out.shift(1).dropna()  # forecast for day t uses data up to t-1


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * np.log(y)


def kupiec_pof(breaches: int, n: int, level: float) -> float:
    p = 1 - level
    if n == 0:
        return np.nan
    phat = breaches / n
    ll_null = _xlogy(n - breaches, 1 - p) + _xlogy(breaches, p)
    ll_alt = _xlogy(n - breaches, 1 - phat) + _xlogy(breaches, phat)
    lr = -2 * (ll_null - ll_alt)
    return float(1 - stats.chi2.cdf(lr, df=1))


def christoffersen_independence(hits: np.ndarray) -> float:
    h = np.asarray(hits, dtype=int)
    prev, cur = h[:-1], h[1:]
    n00 = np.sum((prev == 0) & (cur == 0)); n01 = np.sum((prev == 0) & (cur == 1))
    n10 = np.sum((prev == 1) & (cur == 0)); n11 = np.sum((prev == 1) & (cur == 1))
    if n01 + n11 == 0 or n00 + n10 == 0:
        return np.nan  # no breaches, or nothing but breaches: test undefined
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll_null = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    ll_alt = (_xlogy(n00, 1 - pi0) + _xlogy(n01, pi0)
              + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1))
    lr = -2 * (ll_null - ll_alt)
    return float(1 - stats.chi2.cdf(lr, df=1))


def chance_max_in_window(level: float, n: int, days: int = 20, q: float = 0.95,
                         sims: int = 5000, seed: int = 0) -> int:
    """How many breaches the busiest `days`-day window holds by chance alone.

    Simulates `sims` samples of n independent days, each a breach with
    probability 1 - level, and returns the q-quantile of the busiest window.
    A model whose busiest window exceeds this is clustering beyond chance."""
    rng = np.random.default_rng(seed)
    hits = (rng.random((sims, n)) < (1 - level)).astype(np.int16)
    csum = np.cumsum(np.pad(hits, ((0, 0), (1, 0))), axis=1)
    windows = csum[:, days:] - csum[:, :-days] if n >= days else csum[:, -1:]
    return int(np.quantile(windows.max(axis=1), q))


@dataclass
class BacktestResult:
    var: pd.Series
    returns: pd.Series
    hits: pd.Series
    level: float

    @property
    def n(self) -> int:
        return len(self.hits)

    @property
    def breaches(self) -> int:
        return int(self.hits.sum())

    @property
    def breach_rate(self) -> float:
        return self.breaches / self.n if self.n else np.nan

    @property
    def expected_breaches(self) -> float:
        return self.n * (1 - self.level)

    # --- WHEN the model is wrong, not just how often -----------------------
    @property
    def longest_run(self) -> int:
        """Most consecutive trading days with a breach."""
        best = cur = 0
        for v in self.hits.to_numpy():
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best

    def max_in_window(self, days: int = 20) -> int:
        """Most breaches in any `days`-day window (catches near-consecutive
        clusters that the strict run length misses)."""
        if self.n == 0:
            return 0
        return int(self.hits.rolling(days, min_periods=1).sum().max())

    def worst_window_end(self, days: int = 20):
        return self.hits.rolling(days, min_periods=1).sum().idxmax() if self.n else None

    @property
    def excess_loss(self) -> float:
        """Sum of losses beyond VaR on breach days: how much the model missed by."""
        miss = (-self.returns - self.var).clip(lower=0)
        return float(miss[self.hits == 1].sum())

    @property
    def kupiec_p(self) -> float:
        return kupiec_pof(self.breaches, self.n, self.level)

    @property
    def independence_p(self) -> float:
        return christoffersen_independence(self.hits.to_numpy())

    def verdict(self, alpha: float = 0.05) -> str:
        k, i = self.kupiec_p, self.independence_p
        if np.isnan(k):
            return "Not enough data"
        if k < alpha:
            direction = "too many" if self.breaches > self.expected_breaches else "too few"
            return f"Rejected: {direction} breaches (Kupiec p = {k:.3f})"
        if not np.isnan(i) and i < alpha:
            return f"Breach rate OK, but breaches cluster (independence p = {i:.3f})"
        return f"Not rejected (Kupiec p = {k:.2f}"+ (f", independence p = {i:.2f})" if not np.isnan(i) else ")")


def backtest(returns: pd.Series, level: float = 0.95, window: int = 250,
             method: str = "historical") -> BacktestResult:
    var = rolling_var(returns, level, window, method)
    r = returns.loc[var.index]
    hits = (-r > var).astype(int)
    return BacktestResult(var=var, returns=r, hits=hits, level=level)
