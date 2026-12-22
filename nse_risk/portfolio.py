"""Portfolio returns and where the risk comes from.

Portfolio returns assume daily rebalancing to fixed weights, which is standard
for risk measurement (it describes the risk of holding this mix today).

Risk contribution answers "which holding drives my risk?". It is not the same
as the weight: a 20% position in a volatile, highly correlated sector can
contribute far more than 20% of the risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .metrics import TRADING_DAYS


def normalise(weights: dict[str, float]) -> pd.Series:
    w = pd.Series(weights, dtype=float)
    w = w[w > 0]
    if w.sum() <= 0:
        raise ValueError("At least one weight must be positive")
    return w / w.sum()


def portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    cols = list(weights.index)
    return (returns[cols] * weights).sum(axis=1).rename("Portfolio")


def risk_contributions(returns: pd.DataFrame, weights: pd.Series,
                       level: float = 0.95) -> pd.DataFrame:
    """Euler decomposition of portfolio volatility / parametric VaR.

    marginal_i   = (Sigma w)_i / sigma_p      (how much sigma_p moves per unit of i)
    component_i  = w_i * marginal_i           (components sum exactly to sigma_p)
    """
    cols = list(weights.index)
    cov = returns[cols].cov().to_numpy()
    w = weights.to_numpy()
    sigma_p = float(np.sqrt(w @ cov @ w))
    marginal = cov @ w / sigma_p
    component = w * marginal
    z = -stats.norm.ppf(1 - level)
    out = pd.DataFrame({
        "weight": w,
        "ann_vol": np.sqrt(np.diag(cov) * TRADING_DAYS),
        "vol_contribution": component * np.sqrt(TRADING_DAYS),
        "var_contribution": component * z,
        "pct_of_risk": component / sigma_p,
    }, index=cols)
    return out.sort_values("pct_of_risk", ascending=False)


def diversification_ratio(returns: pd.DataFrame, weights: pd.Series) -> float:
    """Weighted average of individual vols / portfolio vol (>= 1).
    1.0 = no diversification benefit; higher = more benefit."""
    cols = list(weights.index)
    vols = returns[cols].std(ddof=1)
    port = portfolio_returns(returns, weights).std(ddof=1)
    return float((weights * vols).sum() / port)
