"""Keeps the numbers in analysis/README.md honest."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
import bank_correlation as bc  # noqa: E402


@pytest.fixture(scope="module")
def returns():
    px = pd.read_csv(Path(__file__).resolve().parents[1] / "data/banks_adjusted.csv",
                     index_col="date", parse_dates=True)
    return px.pct_change().iloc[1:]


def test_kotak_split_is_adjusted(returns):
    assert returns["KOTAKBANK"].min() > -0.2      # raw data shows a -80% day


def test_correlation_jumps_in_sell_off(returns):
    calm = bc.avg_pairwise_corr(returns.loc[slice(*bc.CALM)])
    sell = bc.avg_pairwise_corr(returns.loc[slice(*bc.SELL_OFF)])
    assert calm == pytest.approx(0.19, abs=0.01)
    assert sell == pytest.approx(0.81, abs=0.01)
