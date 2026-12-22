"""Historical stress replays: how would this portfolio have done in the worst
periods on record?

Episodes are found from the data (deepest drawdowns of a reference index), not
hand-picked, so the list updates itself when new data arrives.
"""
from __future__ import annotations

import pandas as pd

from .metrics import drawdown, drawdown_episodes


def replay(returns: pd.DataFrame, start, end) -> pd.Series:
    """Cumulative return of each column between start and end (inclusive of
    moves after `start`'s close)."""
    window = returns.loc[(returns.index > pd.Timestamp(start)) & (returns.index <= pd.Timestamp(end))]
    return (1 + window).prod() - 1


def stress_table(returns: pd.DataFrame, reference_prices: pd.Series,
                 top: int = 4, min_depth: float = 0.05) -> pd.DataFrame:
    """For each of the reference index's deepest drawdowns, the peak-to-trough
    return of every column of `returns` (portfolio and holdings)."""
    rows = []
    for e in drawdown_episodes(reference_prices, top=top, min_depth=min_depth):
        r = replay(returns, e.peak, e.trough)
        rows.append({"peak": str(e.peak.date()), "trough": str(e.trough.date()),
                     "recovered": str(e.recovery.date()) if e.recovery is not None else "not yet",
                     "days": e.days_to_trough, **r.to_dict()})
    return pd.DataFrame(rows)


def worst_days(returns: pd.Series, n: int = 10) -> pd.DataFrame:
    w = returns.nsmallest(n)
    return pd.DataFrame({"date": w.index.date, "return": w.values})


def path(returns: pd.Series, start, end) -> pd.Series:
    """Wealth path (starting at 1) and running drawdown inside a window."""
    window = returns.loc[(returns.index > pd.Timestamp(start)) & (returns.index <= pd.Timestamp(end))]
    wealth = (1 + window).cumprod()
    return wealth
