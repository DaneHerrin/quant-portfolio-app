"""Performance and risk statistics on daily simple returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def equity_curve(returns: pd.Series | pd.DataFrame, start: float = 1.0):
    return start * (1.0 + returns).cumprod()


def drawdown(returns: pd.Series | pd.DataFrame):
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1.0


def _years(r: pd.Series) -> float:
    if len(r) < 2:
        return len(r) / TRADING_DAYS
    days = (r.index[-1] - r.index[0]).days
    return max(days / 365.25, 1.0 / TRADING_DAYS)


def cagr(r: pd.Series) -> float:
    growth = float((1.0 + r).prod())
    return growth ** (1.0 / _years(r)) - 1.0 if growth > 0 else np.nan


def max_drawdown_duration(r: pd.Series) -> int:
    """Longest stretch (trading days) spent below a prior peak."""
    under = (drawdown(r) < 0).astype(int).to_numpy()
    best = run = 0
    for u in under:
        run = run + 1 if u else 0
        best = max(best, run)
    return int(best)


def summary_stats(r: pd.Series, rf: pd.Series | float = 0.0, bench: pd.Series | None = None) -> pd.Series:
    """One column of the metrics table. `rf` is a daily rate (series or scalar)."""
    r = r.dropna()
    rf_s = rf.reindex(r.index).ffill().fillna(0.0) if isinstance(rf, pd.Series) else pd.Series(rf, index=r.index)
    ex = r - rf_s
    vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    ex_sd = ex.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    dd = drawdown(r)
    cg = cagr(r)
    mdd = dd.min()
    monthly = (1.0 + r).resample("ME").prod() - 1.0
    var95 = r.quantile(0.05)
    out = {
        "Start": r.index[0].date(),
        "End": r.index[-1].date(),
        "Total return": (1.0 + r).prod() - 1.0,
        "CAGR": cg,
        "Volatility (ann.)": vol,
        "Sharpe": ex.mean() / ex_sd * np.sqrt(TRADING_DAYS) if ex_sd > 0 else np.nan,
        "Sortino": ex.mean() * TRADING_DAYS / (downside * np.sqrt(TRADING_DAYS)) if downside > 0 else np.nan,
        "Max drawdown": mdd,
        "Longest drawdown (days)": max_drawdown_duration(r),
        "Calmar": cg / abs(mdd) if mdd < 0 else np.nan,
        "Skew": r.skew(),
        "Excess kurtosis": r.kurt(),
        "VaR 95% (1 day)": var95,
        "CVaR 95% (1 day)": r[r <= var95].mean(),
        "Best day": r.max(),
        "Worst day": r.min(),
        "Positive months": (monthly > 0).mean(),
    }
    if bench is not None:
        b = bench.reindex(r.index).dropna()
        rr = r.reindex(b.index)
        rf_b = rf_s.reindex(b.index)
        exr, exb = rr - rf_b, b - rf_b
        var_b = exb.var(ddof=1)
        beta = exr.cov(exb) / var_b if var_b > 0 else np.nan
        alpha = (exr.mean() - beta * exb.mean()) * TRADING_DAYS
        active = rr - b
        te = active.std(ddof=1) * np.sqrt(TRADING_DAYS)
        up, down = b > 0, b < 0
        out.update({
            "Beta": beta,
            "Alpha (CAPM, ann.)": alpha,
            "Correlation": rr.corr(b),
            "Tracking error": te,
            "Information ratio": active.mean() * TRADING_DAYS / te if te > 0 else np.nan,
            "Up capture": rr[up].mean() / b[up].mean() if up.any() else np.nan,
            "Down capture": rr[down].mean() / b[down].mean() if down.any() else np.nan,
        })
    return pd.Series(out, name=r.name)


def stats_table(returns: pd.DataFrame, rf: pd.Series | float = 0.0, benchmark: str | None = None) -> pd.DataFrame:
    bench = returns[benchmark] if benchmark and benchmark in returns else None
    cols = [summary_stats(returns[c], rf, None if c == benchmark else bench) for c in returns.columns]
    return pd.concat(cols, axis=1)


PCT_ROWS = {"Total return", "CAGR", "Volatility (ann.)", "Max drawdown", "VaR 95% (1 day)",
            "CVaR 95% (1 day)", "Best day", "Worst day", "Positive months", "Alpha (CAPM, ann.)",
            "Tracking error", "Up capture", "Down capture"}


def format_stats(table: pd.DataFrame) -> pd.DataFrame:
    def fmt(row_name, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        if row_name in PCT_ROWS:
            return f"{v:.2%}"
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if isinstance(v, (float, np.floating)):
            return f"{v:.2f}"
        return str(v)
    return pd.DataFrame({c: [fmt(i, table.loc[i, c]) for i in table.index] for c in table.columns},
                        index=table.index)


def rolling_sharpe(returns: pd.DataFrame, rf: pd.Series | float = 0.0, window: int = 252) -> pd.DataFrame:
    rf_s = rf.reindex(returns.index).ffill().fillna(0.0) if isinstance(rf, pd.Series) else rf
    ex = returns.sub(rf_s, axis=0)
    return ex.rolling(window).mean() / ex.rolling(window).std() * np.sqrt(TRADING_DAYS)


def rolling_vol(returns: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS)


def rolling_beta(returns: pd.DataFrame, benchmark: str, window: int = 252) -> pd.DataFrame:
    b = returns[benchmark]
    var = b.rolling(window).var()
    return returns.drop(columns=[benchmark]).apply(lambda s: s.rolling(window).cov(b) / var)


def calendar_returns(returns: pd.DataFrame) -> pd.DataFrame:
    yr = (1.0 + returns).resample("YE").prod() - 1.0
    yr.index = yr.index.year
    return yr


def monthly_table(r: pd.Series) -> pd.DataFrame:
    m = (1.0 + r).resample("ME").prod() - 1.0
    t = pd.DataFrame({"year": m.index.year, "month": m.index.month, "ret": m.to_numpy()})
    table = t.pivot(index="year", columns="month", values="ret")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    table.columns = [months[int(c) - 1] for c in table.columns]
    table["Year"] = calendar_returns(r.to_frame()).iloc[:, 0].reindex(table.index)
    return table
