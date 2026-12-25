"""NSE Market Risk Dashboard - Streamlit app.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nse_risk import backtest, data, metrics, portfolio, stress

st.set_page_config(page_title="NSE Market Risk Dashboard", page_icon="📉", layout="wide")

# ---------------------------------------------------------------- style
# Validated categorical palette (fixed order) + neutral ink for the benchmark.
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CRITICAL = "#dc3c3d"
BENCHMARK = "Nifty 50"


BENCH_GREY = "#8c8c8c"


def color_map(names: list[str]) -> dict[str, str]:
    """Colour follows the entity, never its position in a selection.
    Portfolio = ink (drawn thicker), benchmark = grey dashed, the up-to-8
    other series take the validated palette slots in a fixed order."""
    others = sorted(n for n in names if n not in (BENCHMARK, "Portfolio"))
    cmap = {n: SERIES[i % len(SERIES)] for i, n in enumerate(others)}
    cmap[BENCHMARK] = BENCH_GREY
    cmap["Portfolio"] = INK
    return cmap


def line_style(name: str, cmap: dict[str, str]) -> dict:
    if name == "Portfolio":
        return dict(color=INK, width=3)
    if name == BENCHMARK:
        return dict(color=BENCH_GREY, width=2, dash="dash")
    return dict(color=cmap.get(name, SERIES[0]), width=2)


def style(fig: go.Figure, height: int = 360, yfmt: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont=dict(color=MUTED), tickformat=yfmt)
    return fig


def pct(x: float, d: int = 2) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{d}f}%"


# ---------------------------------------------------------------- data
@st.cache_data
def load_snapshot():
    long = data.load_indices()
    panel = data.close_panel(long)
    vix = panel.pop(data.VIX) if data.VIX in panel else None
    return long, panel, vix


@st.cache_data
def load_upload(file_bytes: bytes):
    import io
    return data.load_adjusted_stocks(io.BytesIO(file_bytes))


@st.cache_data
def chance_max(level: float, n: int) -> int:
    return backtest.chance_max_in_window(level, n, 20)


@st.cache_data
def run_backtest(r: pd.Series, level: float, window: int, method: str):
    b = backtest.backtest(r, level, window, method)
    return b


st.sidebar.title("NSE Market Risk")
source = st.sidebar.radio("Data", ["NSE indices (bundled)", "My stocks (nse-ca-pipeline file)"],
                          help="Upload adjusted_prices.csv from nse-ca-pipeline to analyse stocks.")

long, panel, vix = load_snapshot()
if source.startswith("My stocks"):
    up = st.sidebar.file_uploader("adjusted_prices.csv", type="csv")
    if up is None:
        st.info("Upload the `adjusted_prices.csv` produced by "
                "[nse-ca-pipeline](https://github.com/thandav27/nse-ca-pipeline), "
                "or switch back to the bundled indices.")
        st.stop()
    panel, vix = load_upload(up.getvalue()), None
    if panel.shape[1] < 1 or len(panel) < 60:
        st.error("Need at least 60 overlapping trading days."); st.stop()

start, end = st.sidebar.slider(
    "Period", min_value=panel.index.min().date(), max_value=panel.index.max().date(),
    value=(panel.index.min().date(), panel.index.max().date()), format="MMM YYYY")
panel = panel.loc[str(start):str(end)]
if vix is not None:
    vix = vix.loc[str(start):str(end)]
level = st.sidebar.select_slider("Confidence level", options=[0.95, 0.975, 0.99], value=0.95,
                                 format_func=lambda x: f"{x:.1%}")
window = st.sidebar.select_slider("VaR estimation window (days)", options=[125, 250, 375], value=250)

returns = metrics.simple_returns(panel)
names = list(panel.columns)
cmap = color_map(names)
benchmark = BENCHMARK if BENCHMARK in names else names[0]

st.sidebar.caption(f"Data: {panel.index.min():%d %b %Y} – {panel.index.max():%d %b %Y} · "
                   f"{len(panel)} trading days · source: NSE")
st.sidebar.caption("For education and research only. Not investment advice.")

# ---------------------------------------------------------------- portfolio (shared)
st.sidebar.markdown("---")
st.sidebar.subheader("Portfolio")
defaults = {"Nifty 50": 40, "Nifty Bank": 20, "Nifty IT": 20, "NIFTY Midcap 100": 20}
held = st.sidebar.multiselect("Holdings", names,
                              default=[n for n in defaults if n in names] or names[:3])
weights_raw = {n: st.sidebar.number_input(f"{n} (%)", 0.0, 100.0,
                                          float(defaults.get(n, round(100 / max(len(held), 1)))),
                                          step=5.0, key=f"w_{n}") for n in held}
try:
    weights = portfolio.normalise(weights_raw)
    port_r = portfolio.portfolio_returns(returns, weights)
except ValueError:
    weights, port_r = None, None
    st.sidebar.warning("Give at least one holding a positive weight.")
if weights is not None and abs(sum(weights_raw.values()) - 100) > 0.01:
    st.sidebar.caption(f"Weights sum to {sum(weights_raw.values()):.0f}%; rescaled to 100%.")

st.title("NSE Market Risk Dashboard")
st.caption("Value-at-Risk, drawdowns, volatility and stress tests for Indian equity indices "
           "and portfolios, with a backtest that checks whether the risk model actually works.")

tab_over, tab_var, tab_port, tab_stress, tab_about = st.tabs(
    ["Market overview", "Value-at-Risk & backtest", "Portfolio risk", "Stress tests", "Method & data"])

# ================================================================ overview
with tab_over:
    s = metrics.summary_stats(panel[benchmark])
    c = st.columns(5)
    c[0].metric(f"{benchmark} return", pct(s["total_return"], 1), help="Price return over the selected period")
    c[1].metric("Annualised volatility", pct(s["ann_vol"], 1))
    c[2].metric("Max drawdown", pct(s["max_drawdown"], 1))
    c[3].metric("Worst day", pct(s["worst_day"], 2), help=f"{s['worst_day_date']:%d %b %Y}")
    if vix is not None:
        pctile = (vix < vix.iloc[-1]).mean()
        c[4].metric("India VIX", f"{vix.iloc[-1]:.2f}",
                    help=f"Higher than on {pctile:.0%} of days in the period")

    st.subheader("Performance, rebased to 100")
    default_sel = [n for n in [benchmark, "Nifty Bank", "Nifty IT", "NIFTY Smallcap 100"] if n in names][:4]
    sel = st.multiselect("Series", names, default=default_sel or names[:4], max_selections=6,
                         key="over_sel")
    fig = go.Figure()
    for n in sel:
        rebased = panel[n] / panel[n].iloc[0] * 100
        fig.add_scatter(x=rebased.index, y=rebased, name=n, mode="lines",
                        line=line_style(n, cmap),
                        hovertemplate="%{y:.1f}<extra>" + n + "</extra>")
    st.plotly_chart(style(fig), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader(f"Drawdown from peak: {benchmark}")
        dd = metrics.drawdown(panel[benchmark])
        fig = go.Figure(go.Scatter(x=dd.index, y=dd, mode="lines", fill="tozeroy",
                                   line=dict(color=CRITICAL, width=2), fillcolor="rgba(220,60,61,0.15)",
                                   name="Drawdown", hovertemplate="%{y:.1%}<extra></extra>"))
        st.plotly_chart(style(fig, 300, ".0%"), width="stretch")
    with right:
        if vix is not None:
            st.subheader("Expected vs realised volatility")
            rv = metrics.rolling_vol(returns[benchmark], 20) * 100
            fig = go.Figure()
            fig.add_scatter(x=vix.index, y=vix, name="India VIX (expected, 30-day)",
                            line=dict(color=SERIES[1], width=2),
                            hovertemplate="%{y:.1f}<extra>India VIX</extra>")
            fig.add_scatter(x=rv.index, y=rv, name=f"{benchmark} realised (20-day)",
                            line=dict(color=INK, width=2),
                            hovertemplate="%{y:.1f}<extra>Realised</extra>")
            fig.update_yaxes(title_text="annualised volatility, %")
            st.plotly_chart(style(fig, 300), width="stretch")
            st.caption("India VIX is the options market's forecast of volatility; the black line is "
                       "what actually happened. Both are annualised percentages, on one scale.")
        else:
            st.subheader("Rolling volatility (20-day)")
            rv = metrics.rolling_vol(returns[sel or names[:4]], 20)
            fig = go.Figure()
            for n in rv.columns:
                fig.add_scatter(x=rv.index, y=rv[n], name=n, line=line_style(n, cmap))
            st.plotly_chart(style(fig, 300, ".0%"), width="stretch")

# ================================================================ VaR
with tab_var:
    options = (["Portfolio"] if port_r is not None else []) + names
    target = st.selectbox("Series", options, index=0, key="var_target")
    r = port_r if target == "Portfolio" else returns[target]

    st.subheader(f"One-day risk at {level:.1%} confidence")
    tbl = metrics.risk_table(r, level)
    c = st.columns(4)
    c[0].metric("Historical VaR", pct(tbl.loc["Historical", "VaR"]),
                help=f"On {level:.1%} of days in the period, the loss was no worse than this.")
    c[1].metric("Expected shortfall", pct(tbl.loc["Historical", "Expected shortfall"]),
                help="Average loss on the days that were worse than VaR.")
    c[2].metric("10-day VaR (√t)", pct(metrics.scale_to_horizon(tbl.loc["Historical", "VaR"], 10)),
                help="Square-root-of-time scaling: an approximation, since volatility clusters.")
    st_sk = metrics.summary_stats((1 + r).cumprod())
    c[3].metric("Excess kurtosis", f"{st_sk['excess_kurtosis']:.2f}",
                help="0 for a normal distribution. Higher = fatter tails = more extreme days.")

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure(go.Histogram(x=r, nbinsx=60, marker_color=SERIES[0],
                                     marker_line=dict(color="white", width=1), name="Daily returns",
                                     hovertemplate="%{x:.2%}: %{y} days<extra></extra>"))
        hv, he = tbl.loc["Historical", "VaR"], tbl.loc["Historical", "Expected shortfall"]
        for x, label, dash, ypos in [(-hv, "VaR", "dash", 1.0), (-he, "Expected shortfall", "dot", 0.88)]:
            fig.add_vline(x=x, line=dict(color=CRITICAL, width=2, dash=dash))
            fig.add_annotation(x=x, y=ypos, yref="paper", text=f"{label} {pct(-x)} ",
                               showarrow=False, xanchor="right", yanchor="bottom",
                               bgcolor="white", font=dict(color=INK, size=12))
        fig.update_layout(hovermode="closest", showlegend=False)
        style(fig, 320)
        fig.update_xaxes(tickformat=".1%", title_text="daily return")
        fig.update_yaxes(title_text="number of days")
        st.plotly_chart(fig, width="stretch")
    with right:
        show = tbl.copy()
        for col in show:
            show[col] = show[col].map(lambda v: pct(v))
        st.dataframe(show, width="stretch")
        st.caption("Normal VaR assumes a bell curve; Cornish-Fisher corrects it for skew and fat "
                   "tails; historical VaR uses the actual past days.")

    st.subheader("Backtest: would this model have worked?")
    st.caption(f"Each day, VaR is estimated only from the {window} days before it, then compared "
               "with what actually happened. A breach is a day whose loss exceeded VaR.")
    method = st.radio("Model", ["historical", "parametric", "ewma"], horizontal=True,
                      format_func={"historical": "Historical", "parametric": "Normal",
                                   "ewma": "EWMA (RiskMetrics)"}.get)
    if len(r) <= window + 30:
        st.warning("Select a longer period or a shorter window to run the backtest.")
    else:
        b = run_backtest(r, level, window, method)
        c = st.columns(4)
        c[0].metric("Days tested", b.n)
        c[1].metric("Breaches", b.breaches, delta=f"{b.breaches - b.expected_breaches:+.1f} vs expected",
                    delta_color="inverse")
        c[2].metric("Breach rate", pct(b.breach_rate, 1), help=f"Target {1 - level:.1%}")
        ok = "Not rejected" in b.verdict()
        c[3].markdown(f"**Verdict**  \n{'✅' if ok else '⚠️'} {b.verdict()}")

        st.markdown("**When is the model wrong?** A model can get the count right and still be "
                    "late exactly when losses pile up.")
        c = st.columns(4)
        c[0].metric("Longest run of breaches", f"{b.longest_run} days",
                    help="Most consecutive trading days on which the loss exceeded VaR.")
        we = b.worst_window_end(20)
        chance = chance_max(level, b.n)
        c[1].metric("Most breaches in 20 days", b.max_in_window(20),
                    delta=f"chance alone: up to {chance}", delta_color="off",
                    help=f"Worst 20-day window ends {we:%d %b %Y}. If breaches were independent at "
                         f"the target {1 - level:.1%} rate, the busiest window would hold at most "
                         f"{chance} in 95% of simulated samples of {b.n} days.")
        c[2].metric("Share of breaches in that window", pct(b.max_in_window(20) / max(b.breaches, 1), 0))
        c[3].metric("Total loss beyond VaR", pct(b.excess_loss, 1),
                    help="Sum over breach days of (loss − VaR): how much the model missed by.")

        fig = go.Figure()
        fig.add_bar(x=b.returns.index, y=b.returns, name="Daily return",
                    marker_color=np.where(b.hits == 1, CRITICAL, "#b3b3b3"),
                    hovertemplate="%{y:.2%}<extra></extra>")
        fig.add_scatter(x=b.var.index, y=-b.var, name=f"−VaR {level:.1%}", mode="lines",
                        line=dict(color=INK, width=2), hovertemplate="%{y:.2%}<extra>−VaR</extra>")
        fig.add_bar(x=[None], y=[None], name="Breach", marker_color=CRITICAL)
        st.plotly_chart(style(fig, 340, ".1%"), width="stretch")

        with st.expander("Compare all models on every series"):
            rows = []
            for n in options:
                rr = port_r if n == "Portfolio" else returns[n]
                for m in ("historical", "parametric", "ewma"):
                    bb = run_backtest(rr, level, window, m)
                    rows.append({"series": n, "model": m, "breaches": bb.breaches,
                                 "expected": round(bb.expected_breaches, 1),
                                 "longest run": bb.longest_run,
                                 "max in 20 days": bb.max_in_window(20),
                                 "loss beyond VaR": pct(bb.excess_loss, 1),
                                 "Kupiec p": round(bb.kupiec_p, 3),
                                 "independence p": round(bb.independence_p, 3)
                                 if not np.isnan(bb.independence_p) else None,
                                 "verdict": "pass" if "Not rejected" in bb.verdict() else "fail"})
            comp = pd.DataFrame(rows)
            st.dataframe(comp, width="stretch", hide_index=True)
            passes = comp.pivot(index="series", columns="model", values="verdict")
            st.caption(f"Models passing on every series: "
                       f"{', '.join(m for m in passes if (passes[m] == 'pass').all()) or 'none'}. "
                       "With ~300 test days these tests have limited power: a pass is not proof.")

# ================================================================ portfolio
with tab_port:
    if weights is None:
        st.info("Set portfolio weights in the sidebar.")
    else:
        ps = metrics.summary_stats((1 + port_r).cumprod())
        rc = portfolio.risk_contributions(returns, weights, level)
        c = st.columns(4)
        c[0].metric("Annualised volatility", pct(ps["ann_vol"], 1))
        c[1].metric(f"VaR {level:.1%} (1-day)", pct(metrics.historical_var(port_r, level)))
        c[2].metric("Max drawdown", pct(ps["max_drawdown"], 1))
        c[3].metric("Diversification ratio", f"{portfolio.diversification_ratio(returns, weights):.2f}",
                    help="Average holding volatility ÷ portfolio volatility. 1.00 = no benefit.")

        left, right = st.columns(2)
        with left:
            st.subheader("Weight vs share of risk")
            fig = go.Figure()
            fig.add_bar(y=rc.index, x=rc["weight"], name="Weight", orientation="h",
                        marker_color="#b3b3b3", hovertemplate="%{x:.0%}<extra>Weight</extra>")
            fig.add_bar(y=rc.index, x=rc["pct_of_risk"], name="Share of risk", orientation="h",
                        marker_color=SERIES[0], hovertemplate="%{x:.0%}<extra>Share of risk</extra>")
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, hovermode="y unified")
            fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
            fig.update_xaxes(tickformat=".0%", gridcolor=GRID)
            st.plotly_chart(style(fig, 320), width="stretch")
            top = rc.index[0]
            st.caption(f"**{top}** is {rc.loc[top, 'weight']:.0%} of the money but "
                       f"{rc.loc[top, 'pct_of_risk']:.0%} of the risk. Shares of risk sum to 100% "
                       "(Euler decomposition of portfolio volatility).")
        with right:
            st.subheader("Correlation of daily returns")
            corr = returns[list(weights.index)].corr()
            fig = go.Figure(go.Heatmap(
                z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                colorscale=[[0, "#257de0"], [0.5, "#efefef"], [1, "#ec4647"]],
                text=corr.round(2).values, texttemplate="%{text}", textfont=dict(color=INK),
                hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>", xgap=2, ygap=2,
                colorbar=dict(thickness=10)))
            fig.update_layout(hovermode="closest")
            fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
            st.plotly_chart(style(fig, 320), width="stretch")

        st.subheader("Rolling 60-day correlation with the benchmark")
        st.caption("Diversification is least reliable when it's needed most: correlations "
                   "tend to rise in sell-offs.")
        fig = go.Figure()
        for n in weights.index:
            if n == benchmark:
                continue
            rcorr = returns[n].rolling(60).corr(returns[benchmark])
            fig.add_scatter(x=rcorr.index, y=rcorr, name=n, line=dict(color=cmap[n], width=2),
                            hovertemplate="%{y:.2f}<extra>" + n + "</extra>")
        st.plotly_chart(style(fig, 300), width="stretch")

# ================================================================ stress
with tab_stress:
    ref = st.selectbox("Find the deepest drawdowns of", names, index=names.index(benchmark))
    depth = st.slider("Minimum depth (%)", 3, 20, 5, 1) / 100
    cols = list(weights.index) if weights is not None else names[:4]
    frame = returns[cols].copy()
    if port_r is not None:
        frame["Portfolio"] = port_r
    table = stress.stress_table(frame, panel[ref], top=5, min_depth=depth)
    if table.empty:
        st.info("No drawdown that deep in the selected period.")
    else:
        st.subheader(f"Peak-to-trough episodes of {ref}")
        show = table.copy()
        for col in frame.columns:
            show[col] = show[col].map(lambda v: pct(v, 1))
        st.dataframe(show, width="stretch", hide_index=True)
        st.caption("Each row: what every holding and the portfolio returned from the reference "
                   "index's peak to its trough. Episodes are detected from the data, not hand-picked.")

        i = st.selectbox("Replay episode", range(len(table)),
                         format_func=lambda k: f"{table.loc[k, 'peak']} → {table.loc[k, 'trough']}")
        e = table.loc[i]
        fig = go.Figure()
        for n in frame.columns:
            w_path = stress.path(frame[n], e["peak"], e["trough"])
            fig.add_scatter(x=w_path.index, y=w_path - 1, name=n, mode="lines",
                            line=line_style(n, cmap),
                            hovertemplate="%{y:.1%}<extra>" + n + "</extra>")
        st.plotly_chart(style(fig, 340, ".0%"), width="stretch")

    target_w = port_r if port_r is not None else returns[benchmark]
    st.subheader("Ten worst days" + (" for the portfolio" if port_r is not None else ""))
    wd = stress.worst_days(target_w, 10)
    wd["return"] = wd["return"].map(lambda v: pct(v))
    st.dataframe(wd, hide_index=True)

# ================================================================ about
with tab_about:
    st.markdown(f"""
**Data.** End-of-day values of 9 NSE equity indices and India VIX,
{panel.index.min():%d %b %Y} – {panel.index.max():%d %b %Y}, from NSE's published index files.
Returns are price returns (dividends excluded). Upload a file from
[nse-ca-pipeline](https://github.com/thandav27/nse-ca-pipeline) to analyse individual stocks
on split- and bonus-adjusted prices.

**Value-at-Risk.** Historical (empirical quantile), Normal (parametric), Cornish-Fisher
(Normal corrected for skew and kurtosis) and EWMA (RiskMetrics, λ = 0.94). Expected shortfall
is the average loss beyond VaR.

**Backtest.** Rolling, out-of-sample: each day's VaR uses only earlier data. The Kupiec test checks
the breach *rate*; the Christoffersen test checks whether breaches *cluster*. p < 0.05 = reject.

**Risk contribution.** Euler decomposition of portfolio volatility; contributions sum to the total.

**Stress tests.** Peak-to-trough returns during the reference index's deepest drawdowns,
detected automatically.

*For education and research only. Not investment advice.*
""")
    st.download_button("Download the price data (CSV)", panel.to_csv().encode(),
                       file_name="nse_index_closes.csv", mime="text/csv")
