"""Quant Portfolio Lab: build portfolios, compare them with benchmarks, and run
Carhart four-factor regressions and rebalancing backtests.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pandas as pd
import streamlit as st

from quantapp import charts, factors as fx, metrics as mx
from quantapp import net
from quantapp.data import DataError, clean_tickers, load_factors, load_prices
from quantapp.portfolio import (REBALANCE_RULES, Portfolio, PortfolioStore, benchmark_backtest,
                                run_backtest)

st.set_page_config(page_title="Quant Portfolio Lab", layout="wide")

store = PortfolioStore()


# ---------------------------------------------------------------------------
# Cached data access
# ---------------------------------------------------------------------------
@st.cache_data(ttl=6 * 3600, show_spinner="Loading prices...")
def cached_prices(tickers: tuple[str, ...], start: dt.date, end: dt.date, source: str) -> pd.DataFrame:
    return load_prices(list(tickers), start, end, source=source)


@st.cache_data(ttl=12 * 3600, show_spinner="Loading Fama-French and momentum factors...")
def cached_factors(freq: str, source: str) -> pd.DataFrame:
    return load_factors(freq, source="demo" if source == "demo" else "french")


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Quant Portfolio Lab")
source_label = st.sidebar.radio(
    "Data source",
    ["Live: Yahoo Finance + Ken French", "Demo: simulated data (offline)"],
    index=1 if os.environ.get("QUANTAPP_DEFAULT_SOURCE", "").lower() == "demo" else 0,
    help="Demo data is a seeded simulation with known factor loadings. Use it to try the app offline.",
)
source = "demo" if source_label.startswith("Demo") else "yahoo"

saved = store.load()
names = sorted(saved)
selected = st.sidebar.multiselect("Portfolios to analyze", names, default=names[:2])
bench_text = st.sidebar.text_input("Benchmarks (comma separated)", "SPY")
benchmarks = clean_tickers(bench_text.replace(";", ",").split(","))

c1, c2 = st.sidebar.columns(2)
start = c1.date_input("Start", dt.date(2015, 1, 1), min_value=dt.date(1990, 1, 1))
end = c2.date_input("End", dt.date.today())
initial = st.sidebar.number_input("Starting value ($)", 1_000.0, 1e9, 10_000.0, step=1_000.0)
cost_bps = st.sidebar.number_input("Trading cost per rebalance (bps of traded value)", 0.0, 200.0, 0.0, step=1.0)

with st.sidebar.expander("Risk-free rate and factor model", expanded=False):
    rf_mode = st.radio("Risk-free rate", ["Ken French RF (1-month T-bill)", "Constant"], index=0)
    rf_const = st.number_input("Constant annual risk-free rate (%)", 0.0, 20.0, 2.0, step=0.25) / 100
    reg_freq = st.radio("Regression frequency", ["monthly", "daily"], index=0,
                        help="Monthly matches the standard academic setup. Daily gives more observations "
                             "but noisier, autocorrelated residuals.")
    cov_label = st.selectbox("Standard errors", list(fx.COV_TYPES), index=0)
    cov_type = fx.COV_TYPES[cov_label]
    roll_default = 36 if reg_freq == "monthly" else 252
    roll_window = st.number_input("Rolling regression window (periods)", 12, 2000, roll_default, step=1)
    roll_metric_window = st.number_input("Rolling Sharpe window (trading days)", 21, 1260, 252, step=21)

if st.sidebar.button("Refresh market data"):
    st.cache_data.clear()
    st.rerun()

tabs = st.tabs(["Portfolios", "Performance", "Carhart factors", "Holdings", "Export"])


# ---------------------------------------------------------------------------
# Tab 1: build and save portfolios
# ---------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Build a portfolio")
    choice = st.selectbox("Edit a saved portfolio or start a new one", ["New portfolio"] + names)
    base = saved.get(choice) if choice != "New portfolio" else None

    left, right = st.columns([2, 1])
    with left:
        name = st.text_input("Name", value=base.name if base else "")
        mode_label = st.radio("Enter positions as", ["Weights (%)", "Dollar amounts"], horizontal=True,
                              index=1 if base and base.mode == "amount" else 0)
        mode = "amount" if mode_label.startswith("Dollar") else "weight"
        rules = list(REBALANCE_RULES)
        rebalance = st.selectbox("Rebalancing", rules,
                                 index=rules.index(base.rebalance) if base else rules.index("quarterly"),
                                 help="'none' is buy and hold: weights drift with prices.")
        notes = st.text_area("Notes or thesis", value=base.notes if base else "", height=80)
    with right:
        if base:
            st.caption(f"Last saved {base.updated}")
        st.markdown("**Tips**")
        st.caption("Use Yahoo Finance symbols (BRK-B, not BRK.B). Weights are rescaled to add up to 100%, "
                   "so you can enter 1, 1, 2 for a 25/25/50 split. Dollar amounts become weights at the start date.")

    if base:
        rows = [{"Ticker": t, "Value": v} for t, v in base.holdings.items()]
    else:
        rows = [{"Ticker": "", "Value": None}] * 5
    editor = st.data_editor(
        pd.DataFrame(rows), num_rows="dynamic", width="stretch", key=f"editor_{choice}",
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", required=False),
            "Value": st.column_config.NumberColumn("Weight (%)" if mode == "weight" else "Amount ($)",
                                                   min_value=-1e9, format="%.2f"),
        },
    )
    holdings = {}
    for _, r in editor.iterrows():
        t = str(r["Ticker"] or "").strip().upper()
        if t and pd.notna(r["Value"]) and float(r["Value"]) != 0:
            holdings[t] = holdings.get(t, 0.0) + float(r["Value"])

    if holdings:
        w = pd.Series(holdings) / sum(holdings.values())
        st.caption("Target weights: " + ", ".join(f"{t} {v:.1%}" for t, v in w.items()))

    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("Save portfolio", type="primary"):
        if not name.strip():
            st.error("Give the portfolio a name first.")
        elif not holdings:
            st.error("Add at least one ticker with a weight or amount.")
        else:
            try:
                store.save(Portfolio(name=name.strip(), holdings=holdings, mode=mode,
                                     rebalance=rebalance, notes=notes))
                if base and base.name != name.strip():
                    st.info(f"Saved as a new portfolio '{name.strip()}'. '{base.name}' is unchanged.")
                st.success(f"Saved '{name.strip()}'.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))
    if base and b2.button("Delete portfolio"):
        store.delete(base.name)
        st.rerun()

    if saved:
        st.divider()
        st.subheader("Saved portfolios")
        summary = pd.DataFrame([{
            "Name": p.name,
            "Holdings": ", ".join(f"{t} {v:.0%}" for t, v in p.weights().items()),
            "Rebalancing": p.rebalance,
            "Notes": p.notes,
        } for p in saved.values()])
        st.dataframe(summary, width="stretch", hide_index=True)
        st.caption(f"Stored in {store.path}. Commit this file to sync portfolios across your devices.")


# ---------------------------------------------------------------------------
# Run the analysis
# ---------------------------------------------------------------------------
ports = [saved[n] for n in selected if n in saved]
if not ports and not benchmarks:
    for t in tabs[1:]:
        with t:
            st.info("Save a portfolio on the Portfolios tab and pick it in the sidebar to see results.")
    st.stop()

if start >= end:
    st.error("The start date has to be before the end date.")
    st.stop()

all_tickers = tuple(sorted(set(benchmarks) | {t for p in ports for t in p.tickers}))
try:
    prices = cached_prices(all_tickers, start, end, source)
except Exception as e:  # DataError carries its own hint; anything else gets one here
    msg = str(e) if isinstance(e, DataError) else f"Couldn't load prices ({type(e).__name__}: {e}). {net.explain(e)}"
    st.error(msg)
    st.caption("To see exactly where it fails, run `python scripts/check_data.py` in the app folder. "
               "Picking the Demo data source in the sidebar lets you try the app offline.")
    st.stop()

missing = [t for t in all_tickers if t not in prices.columns or prices[t].notna().sum() < 3]
if missing:
    st.warning("No usable price history for: " + ", ".join(missing) + ". They are left out.")

results, errors = [], []
for p in ports:
    try:
        results.append(run_backtest(prices, p.weights(), p.rebalance, cost_bps, initial, name=p.name))
    except ValueError as e:
        errors.append(str(e))
bench_results = []
for b in benchmarks:
    if b in missing:
        continue
    try:
        bench_results.append(benchmark_backtest(prices, b, initial))
    except ValueError as e:
        errors.append(str(e))
for e in errors:
    st.warning(e)

all_results = results + bench_results
if not all_results:
    st.error("Nothing to analyze with the current inputs.")
    st.stop()

returns = pd.concat([r.returns for r in all_results], axis=1, join="inner").dropna()
if len(returns) < 20:
    st.error("The portfolios and benchmarks share fewer than 20 trading days. Widen the dates or check tickers.")
    st.stop()
common_start = returns.index[0].date()
if any(r.returns.index[0].date() < common_start for r in all_results):
    st.info(f"All series are compared from {common_start}, the first date every holding and benchmark has prices.")

bench_names = [r.name for r in bench_results]
names_all = list(returns.columns)
colors = charts.color_map(names_all)
primary_bench = bench_names[0] if bench_names else None

# Risk-free rate (daily)
factors_daily, factors_reg, factor_error = None, None, None
try:
    factors_daily = cached_factors("daily", source)
    factors_reg = factors_daily if reg_freq == "daily" else cached_factors("monthly", source)
except Exception as e:
    factor_error = str(e)

if rf_mode.startswith("Ken") and factors_daily is not None:
    rf = factors_daily["RF"].reindex(returns.index).ffill().fillna(factors_daily["RF"].iloc[-1])
else:
    rf = pd.Series((1 + rf_const) ** (1 / 252) - 1, index=returns.index)
    if rf_mode.startswith("Ken") and factor_error:
        st.caption(f"Using a constant {rf_const:.2%} risk-free rate because the factor data didn't load.")

equity = initial * (1 + returns).cumprod()
prior = prices.index[prices.index < returns.index[0]]
anchor = prior[-1] if len(prior) else returns.index[0] - pd.Timedelta(days=1)
equity = pd.concat([pd.DataFrame([[initial] * len(names_all)], columns=names_all, index=[anchor]), equity])
stats = mx.stats_table(returns, rf, primary_bench)


# ---------------------------------------------------------------------------
# Tab 2: performance
# ---------------------------------------------------------------------------
with tabs[1]:
    log_scale = st.toggle("Log scale", value=False)
    st.plotly_chart(charts.growth_chart(equity, colors, bench_names, log=log_scale, initial=initial), width="stretch")
    st.plotly_chart(charts.drawdown_chart(mx.drawdown(returns), colors, bench_names), width="stretch")

    st.subheader("Statistics")
    st.caption(f"Sharpe, Sortino and alpha use the {'Ken French T-bill' if rf_mode.startswith('Ken') and factors_daily is not None else 'constant'} "
               f"risk-free rate. Beta, alpha, tracking error and capture ratios are measured against "
               f"{primary_bench or 'no benchmark'}.")
    st.dataframe(mx.format_stats(stats), width="stretch")

    a, b = st.columns(2)
    with a:
        st.plotly_chart(charts.rolling_chart(mx.rolling_sharpe(returns, rf, int(roll_metric_window)), colors,
                                             f"Rolling Sharpe ({int(roll_metric_window)} days)", bench_names,
                                             ref=0), width="stretch")
    with b:
        st.plotly_chart(charts.rolling_chart(mx.rolling_vol(returns, 63), colors,
                                             "Rolling volatility (63 days, annualized)", bench_names,
                                             fmt=".1%", yfmt=".0%"), width="stretch")
    if primary_bench and len(names_all) > 1:
        st.plotly_chart(charts.rolling_chart(mx.rolling_beta(returns, primary_bench, int(roll_metric_window)),
                                             colors, f"Rolling beta to {primary_bench} ({int(roll_metric_window)} days)",
                                             ref=1), width="stretch")

    a, b = st.columns([3, 2])
    with a:
        st.plotly_chart(charts.annual_returns_chart(mx.calendar_returns(returns), colors), width="stretch")
    with b:
        st.plotly_chart(charts.risk_return_scatter(stats, colors), width="stretch")

    st.subheader("Monthly returns")
    pick = st.selectbox("Series", names_all, key="monthly_pick")
    st.plotly_chart(charts.heatmap(mx.monthly_table(returns[pick]), f"{pick}: monthly returns", pct=True),
                    width="stretch")


# ---------------------------------------------------------------------------
# Tab 3: Carhart four-factor model
# ---------------------------------------------------------------------------
def interpret(fit: fx.FactorFit) -> list[str]:
    ct = fit.coef_table()
    s = fit.summary()
    out = []
    mb = ct.loc["Mkt-RF"]
    kind = ("defensive: it moves less than the market" if mb["ci high"] < 1 else
            "aggressive: it moves more than the market" if mb["ci low"] > 1 else
            "statistically indistinguishable from a beta of 1")
    out.append(f"Market beta is {mb['coef']:.2f} (95% CI {mb['ci low']:.2f} to {mb['ci high']:.2f}), "
               f"so the portfolio is {kind}.")
    labels = {"SMB": ("small-cap", "large-cap"), "HML": ("value", "growth"), "Mom": ("momentum", "anti-momentum")}
    for f, (pos, neg) in labels.items():
        if f not in ct.index:
            continue
        r = ct.loc[f]
        if r["p"] < 0.05:
            out.append(f"{f} loading of {r['coef']:.2f} is significant (t = {r['t']:.2f}): a real "
                       f"{pos if r['coef'] > 0 else neg} tilt.")
        else:
            out.append(f"{f} loading of {r['coef']:.2f} is not significant at 5% (t = {r['t']:.2f}).")
    a = ct.loc["Alpha"]
    sig = "significant" if a["p"] < 0.05 else "not significant"
    out.append(f"Alpha is {s['Alpha annualized']:.2%} a year (t = {a['t']:.2f}, p = {a['p']:.3f}), {sig} at 5%.")
    if s["Condition number"] > 100:
        out.append(f"The condition number is {s['Condition number']:.0f}; check the VIFs before reading much into "
                   "individual style loadings.")
    if s["Observations"] < 60 and fit.freq == "monthly":
        out.append(f"Only {s['Observations']} monthly observations, so the tests have limited power.")
    return out


with tabs[2]:
    if factors_reg is None:
        st.error("The Fama-French and momentum factors didn't load, so the regression can't run. "
                 f"Details: {factor_error}")
    else:
        target = st.selectbox("Run the regression on", names_all, key="ff_pick")
        model = st.radio("Model", list(fx.MODELS), index=2, horizontal=True)
        try:
            fit = fx.fit_factor_model(returns[target], factors_reg, reg_freq, model, cov_type)
        except ValueError as e:
            st.error(str(e))
            fit = None
        if fit is not None:
            s = fit.summary()
            fac_last = factors_reg.index[-1].date()
            st.caption(f"{reg_freq.capitalize()} excess returns over the T-bill rate, {s['Start']} to {s['End']}, "
                       f"{s['Observations']} observations, {cov_label} standard errors. "
                       f"Ken French factors currently run through {fac_last}.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Alpha (annualized)", f"{s['Alpha annualized']:.2%}", f"t = {s['Alpha t-stat']:.2f}",
                      delta_color="off")
            m2.metric("Market beta", f"{fit.results.params['Mkt-RF']:.2f}")
            m3.metric("Adj. R-squared", f"{s['Adj. R-squared']:.3f}")
            m4.metric("Residual vol (ann.)", f"{s['Residual vol (ann.)']:.2%}")

            for line in interpret(fit):
                st.markdown(f"- {line}")

            a, b = st.columns([3, 2])
            ct = fit.coef_table()
            with a:
                st.plotly_chart(charts.coef_chart(ct), width="stretch")
            with b:
                st.dataframe(ct.style.format({"coef": "{:.4f}", "std err": "{:.4f}", "t": "{:.2f}", "p": "{:.3f}",
                                              "ci low": "{:.4f}", "ci high": "{:.4f}"}), width="stretch")
                if len(fit.X.columns) > 1:
                    st.dataframe(fit.vif().to_frame().style.format("{:.2f}"), width="stretch")

            st.plotly_chart(charts.attribution_chart(fit.attribution()), width="stretch")

            roll = fx.rolling_loadings(returns[target], factors_reg, reg_freq, int(roll_window), model)
            if roll.empty:
                st.info(f"Not enough observations for a {int(roll_window)}-period rolling window.")
            else:
                st.plotly_chart(charts.rolling_loadings_chart(roll, int(roll_window), reg_freq), width="stretch")
                st.plotly_chart(charts.rolling_alpha_chart(roll, int(roll_window), reg_freq), width="stretch")

            with st.expander("Model comparison: CAPM vs Fama-French 3 vs Carhart"):
                st.caption("Each cell is coefficient (t-stat).")
                st.dataframe(fx.compare_models(returns[target], factors_reg, reg_freq, cov_type), width="stretch")
            with st.expander("Diagnostics"):
                diag = s.drop(["Start", "End"]).to_frame("value")
                diag["value"] = diag["value"].map(lambda v: f"{v:,.4f}" if isinstance(v, float) else str(v))
                st.dataframe(diag, width="stretch")
                st.plotly_chart(charts.heatmap(fx.factor_correlations(factors_reg, fit.y.index[0], fit.y.index[-1]),
                                               "Factor correlations over the sample"), width="stretch")
            with st.expander("Full statsmodels output"):
                st.code(fit.results.summary().as_text())


# ---------------------------------------------------------------------------
# Tab 4: holdings
# ---------------------------------------------------------------------------
with tabs[3]:
    if not results:
        st.info("Pick a saved portfolio in the sidebar to see its holdings.")
    else:
        pr = {r.name: r for r in results}
        which = st.selectbox("Portfolio", list(pr), key="hold_pick")
        r = pr[which]
        if r.dropped:
            st.warning("Left out for missing prices: " + ", ".join(r.dropped))
        st.plotly_chart(charts.weights_chart(r.weights, f"{which}: weights over time ({r.rebalance} rebalancing)"),
                        width="stretch")
        reb = r.turnover[r.turnover > 0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Rebalances", f"{len(reb)}")
        years = max((r.returns.index[-1] - r.returns.index[0]).days / 365.25, 1e-9)
        c2.metric("Average annual turnover", f"{reb.sum() / years:.1%}")
        c3.metric("Total trading costs", f"${r.costs.sum():,.0f}")

        hold_ret = prices[list(r.target.index)].pct_change().loc[r.returns.index]
        hold_stats = mx.stats_table(hold_ret.dropna(), rf)
        cols = ["CAGR", "Volatility (ann.)", "Sharpe", "Max drawdown"]
        tbl = hold_stats.loc[cols].T
        tbl.insert(0, "Target weight", r.target)
        tbl.insert(1, "Current weight", r.weights.iloc[-1])
        st.dataframe(tbl.style.format({"Target weight": "{:.1%}", "Current weight": "{:.1%}", "CAGR": "{:.2%}",
                                       "Volatility (ann.)": "{:.2%}", "Sharpe": "{:.2f}",
                                       "Max drawdown": "{:.2%}"}), width="stretch")
        if len(hold_ret.columns) > 1:
            st.plotly_chart(charts.heatmap(hold_ret.corr(), "Correlation of daily returns"), width="stretch")


# ---------------------------------------------------------------------------
# Tab 5: export
# ---------------------------------------------------------------------------
with tabs[4]:
    st.download_button("Daily returns (CSV)", returns.to_csv().encode(), "daily_returns.csv", "text/csv")
    st.download_button("Equity curves (CSV)", equity.to_csv().encode(), "equity_curves.csv", "text/csv")
    st.download_button("Statistics (CSV)", stats.to_csv().encode(), "statistics.csv", "text/csv")
    if factors_reg is not None:
        try:
            texts = []
            for n in names_all:
                f = fx.fit_factor_model(returns[n], factors_reg, reg_freq, "Carhart", cov_type)
                texts.append(f"===== {n} =====\n{f.results.summary().as_text()}\n")
            st.download_button("Carhart regressions (TXT)", "\n".join(texts).encode(), "carhart_regressions.txt",
                               "text/plain")
        except ValueError as e:
            st.caption(f"Regression export unavailable: {e}")
