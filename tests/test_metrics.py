import numpy as np
import pandas as pd
import pytest
from scipy import stats

from nse_risk import backtest, metrics, portfolio, stress


@pytest.fixture
def normal_returns():
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(0.0005, 0.01, 50_000))


def test_historical_var_is_the_empirical_quantile():
    r = pd.Series(np.arange(-50, 50) / 1000)          # -5.0% ... +4.9%
    assert metrics.historical_var(r, 0.95) == pytest.approx(-np.quantile(r, 0.05))


def test_historical_es_is_mean_of_tail():
    r = pd.Series([-0.10, -0.05, 0.0, 0.01, 0.02] * 20)
    # worst 20% are all -0.10 at the 80% level
    assert metrics.historical_es(r, 0.80) == pytest.approx(0.10)


def test_parametric_var_matches_formula():
    r = pd.Series([0.01, -0.02, 0.015, -0.005, 0.0, 0.02, -0.01])
    expected = -(r.mean() + stats.norm.ppf(0.05) * r.std(ddof=1))
    assert metrics.parametric_var(r, 0.95) == pytest.approx(expected)


def test_methods_agree_on_normal_data(normal_returns):
    h = metrics.historical_var(normal_returns, 0.99)
    p = metrics.parametric_var(normal_returns, 0.99)
    cf = metrics.cornish_fisher_var(normal_returns, 0.99)
    assert h == pytest.approx(p, rel=0.03)
    assert cf == pytest.approx(p, rel=0.03)  # no skew/kurtosis -> no correction


def test_es_is_at_least_var(normal_returns):
    for lvl in (0.95, 0.99):
        assert metrics.historical_es(normal_returns, lvl) >= metrics.historical_var(normal_returns, lvl)
        assert metrics.parametric_es(normal_returns, lvl) >= metrics.parametric_var(normal_returns, lvl)


def test_cornish_fisher_raises_var_for_fat_tails():
    rng = np.random.default_rng(1)
    fat = pd.Series(stats.t.rvs(df=3, size=50_000, random_state=rng) * 0.01)
    assert metrics.cornish_fisher_var(fat, 0.99) > metrics.parametric_var(fat, 0.99)


def test_sqrt_time_scaling():
    assert metrics.scale_to_horizon(0.02, 10) == pytest.approx(0.02 * np.sqrt(10))


def test_drawdown_and_episodes():
    idx = pd.bdate_range("2025-01-01", periods=9)
    p = pd.Series([100, 110, 99, 88, 110, 120, 108, 114, 119], index=idx)
    dd = metrics.drawdown(p)
    assert dd.min() == pytest.approx(88 / 110 - 1)
    eps = metrics.drawdown_episodes(p, top=5, min_depth=0.05)
    assert len(eps) == 2
    first = eps[0]  # deepest first
    assert first.peak == idx[1] and first.trough == idx[3] and first.recovery == idx[4]
    assert eps[1].recovery is None                       # 120 not regained
    assert eps[1].depth == pytest.approx(108 / 120 - 1)


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    assert backtest.kupiec_pof(50, 1000, 0.95) > 0.9     # exactly 5%
    assert backtest.kupiec_pof(90, 1000, 0.95) < 0.001   # 9% breaches
    assert backtest.kupiec_pof(10, 1000, 0.95) < 0.001   # 1% breaches (too conservative)


def test_independence_test_detects_clustering():
    rng = np.random.default_rng(0)
    scattered = (rng.random(1000) < 0.05).astype(int)
    clustered = np.zeros(1000, dtype=int)
    clustered[100:125] = 1; clustered[600:625] = 1      # same count, bunched
    assert backtest.christoffersen_independence(scattered) > 0.05
    assert backtest.christoffersen_independence(clustered) < 0.001


def test_rolling_var_has_no_look_ahead(normal_returns):
    r = normal_returns.iloc[:400].copy()
    r.index = pd.bdate_range("2024-01-01", periods=400)
    base = backtest.rolling_var(r, 0.95, 250, "historical")
    shocked = r.copy(); shocked.iloc[320] = -0.5        # crash on day 320
    after = backtest.rolling_var(shocked, 0.95, 250, "historical")
    # forecasts up to and including day 320 must not know about the crash
    assert base.loc[: r.index[320]].equals(after.loc[: r.index[320]])
    assert not base.loc[r.index[321]:].equals(after.loc[r.index[321]:])


def test_ewma_backtest_starts_with_others(normal_returns):
    r = normal_returns.iloc[:400].copy(); r.index = pd.bdate_range("2024-01-01", periods=400)
    h = backtest.backtest(r, 0.95, 250, "historical")
    e = backtest.backtest(r, 0.95, 250, "ewma")
    assert h.var.index[0] == e.var.index[0]


def test_backtest_on_well_specified_model_is_not_rejected(normal_returns):
    r = normal_returns.iloc[:3000].copy(); r.index = pd.bdate_range("2014-01-01", periods=3000)
    b = backtest.backtest(r, 0.95, 250, "parametric")
    assert b.kupiec_p > 0.05


def _toy_returns():
    rng = np.random.default_rng(7)
    cov = np.array([[1.0, 0.6, 0.2], [0.6, 1.5, 0.3], [0.2, 0.3, 0.8]]) * 1e-4
    x = rng.multivariate_normal([0, 0, 0], cov, 5000)
    return pd.DataFrame(x, columns=["A", "B", "C"])


def test_risk_contributions_sum_to_portfolio_vol():
    r = _toy_returns()
    w = portfolio.normalise({"A": 50, "B": 30, "C": 20})
    rc = portfolio.risk_contributions(r, w)
    port_vol = portfolio.portfolio_returns(r, w).std(ddof=1) * np.sqrt(252)
    assert rc["vol_contribution"].sum() == pytest.approx(port_vol, rel=1e-9)
    assert rc["pct_of_risk"].sum() == pytest.approx(1.0)


def test_weights_are_normalised_and_zero_weights_dropped():
    w = portfolio.normalise({"A": 2, "B": 2, "C": 0})
    assert list(w.index) == ["A", "B"] and w.sum() == pytest.approx(1)


def test_diversification_ratio_is_at_least_one():
    r = _toy_returns()
    w = portfolio.normalise({"A": 1, "B": 1, "C": 1})
    assert portfolio.diversification_ratio(r, w) >= 1.0


def test_stress_replay_compounds_returns():
    idx = pd.bdate_range("2025-01-01", periods=4)
    r = pd.DataFrame({"X": [0.0, -0.10, -0.10, 0.05]}, index=idx)
    # from idx[0] close to idx[2] close: two -10% days
    assert stress.replay(r, idx[0], idx[2])["X"] == pytest.approx(0.9 * 0.9 - 1)


def _result(hits, returns=None, var=None):
    idx = pd.bdate_range("2025-01-01", periods=len(hits))
    h = pd.Series(hits, index=idx)
    r = pd.Series(returns if returns is not None else [-0.03 if x else 0.0 for x in hits], index=idx)
    v = pd.Series(var if var is not None else [0.02] * len(hits), index=idx)
    return backtest.BacktestResult(var=v, returns=r, hits=h, level=0.95)


def test_longest_run_counts_consecutive_breaches():
    assert _result([0, 1, 1, 1, 0, 1, 0]).longest_run == 3
    assert _result([0, 0, 0]).longest_run == 0


def test_max_in_window_catches_near_consecutive_clusters():
    alternating = [1, 0] * 10                      # never two in a row...
    b = _result(alternating)
    assert b.longest_run == 1
    assert b.max_in_window(20) == 10               # ...but 10 breaches in 20 days


def test_excess_loss_sums_misses_on_breach_days():
    b = _result([1, 0, 1], returns=[-0.05, -0.01, -0.03], var=[0.02, 0.02, 0.02])
    assert b.excess_loss == pytest.approx(0.03 + 0.01)


def test_chance_benchmark_for_window_clusters():
    # simulated: independent 5% breaches over 294 days -> busiest 20-day window <= 5
    assert backtest.chance_max_in_window(0.95, 294, 20) == 5
    assert backtest.chance_max_in_window(0.99, 294, 20) == 2
