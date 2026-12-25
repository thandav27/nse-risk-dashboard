"""Checks on the shipped NSE snapshot: the data is complete and the headline
numbers quoted in the README stay true."""
import pandas as pd
import pytest

from nse_risk import backtest, data, metrics


@pytest.fixture(scope="module")
def panel():
    return data.close_panel(data.load_indices())


def test_snapshot_is_complete_and_aligned(panel):
    assert panel.shape[1] == 10
    assert panel.isna().sum().sum() == 0
    assert panel.index.is_monotonic_increasing and panel.index.is_unique
    assert len(panel) >= 500


def test_nifty_max_drawdown_matches_readme(panel):
    dd = metrics.drawdown(panel["Nifty 50"])
    assert dd.min() == pytest.approx(-0.1556, abs=5e-4)
    assert dd.idxmin() == pd.Timestamp("2026-10-08")


def test_simple_var_fails_and_ewma_passes_for_nifty(panel):
    r = metrics.simple_returns(panel["Nifty 50"])
    assert backtest.backtest(r, 0.95, 250, "historical").kupiec_p < 0.05
    assert backtest.backtest(r, 0.95, 250, "ewma").kupiec_p > 0.05


def test_historical_var_clusters_more_than_ewma_on_nifty(panel):
    r = metrics.simple_returns(panel["Nifty 50"])
    h = backtest.backtest(r, 0.95, 250, "historical")
    e = backtest.backtest(r, 0.95, 250, "ewma")
    assert (h.longest_run, h.max_in_window(20)) == (3, 11)
    assert (e.longest_run, e.max_in_window(20)) == (1, 6)
