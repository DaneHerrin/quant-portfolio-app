"""Carhart four-factor (and nested CAPM / Fama-French 3) regressions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

from .data import FACTOR_COLS

MODELS = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "Carhart": ["Mkt-RF", "SMB", "HML", "Mom"],
}
PERIODS_PER_YEAR = {"monthly": 12, "daily": 252}
COV_TYPES = {
    "Newey-West (HAC)": "HAC",
    "HC3 (heteroskedasticity-robust)": "HC3",
    "Classical OLS": "nonrobust",
}


def to_frequency(daily_returns: pd.Series | pd.DataFrame, freq: str, drop_partial: bool = True):
    """Compound daily returns to monthly (month-end stamps); daily passes through."""
    if freq == "daily":
        return daily_returns
    m = (1.0 + daily_returns).resample("ME").prod() - 1.0
    if drop_partial and len(daily_returns):
        first, last = daily_returns.index[0], daily_returns.index[-1]
        if first.day > 7:                                    # started mid-month
            m = m.iloc[1:]
        if (last + pd.offsets.MonthEnd(0) - last).days > 5:  # ends mid-month
            m = m.iloc[:-1]
    return m


def newey_west_lags(n: int) -> int:
    return max(1, int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def build_design(daily_returns: pd.Series, factors: pd.DataFrame, freq: str, model: str = "Carhart"):
    """Excess portfolio return y and factor matrix X on common dates."""
    r = to_frequency(daily_returns.dropna(), freq)
    fac = factors.copy()
    if freq == "monthly":
        r.index = r.index.to_period("M")
        fac.index = fac.index.to_period("M")
    df = pd.concat([r.rename("ret"), fac], axis=1, join="inner").dropna()
    if freq == "monthly":
        df.index = df.index.to_timestamp(how="end").normalize()
    y = (df["ret"] - df["RF"]).rename("excess")
    X = df[MODELS[model]]
    return y, X


@dataclass
class FactorFit:
    model: str
    freq: str
    cov_type: str
    results: object               # statsmodels RegressionResults
    y: pd.Series
    X: pd.DataFrame

    @property
    def ppy(self) -> int:
        return PERIODS_PER_YEAR[self.freq]

    def coef_table(self) -> pd.DataFrame:
        res = self.results
        ci = res.conf_int()
        t = pd.DataFrame({
            "coef": res.params,
            "std err": res.bse,
            "t": res.tvalues,
            "p": res.pvalues,
            "ci low": ci[0],
            "ci high": ci[1],
        })
        t.index = ["Alpha" if i == "const" else i for i in t.index]
        return t

    def summary(self) -> pd.Series:
        res = self.results
        resid = res.resid
        jb, jb_p, skew, kurt = jarque_bera(resid)
        a = res.params["const"]
        return pd.Series({
            "Observations": int(res.nobs),
            "Start": self.y.index[0].date(),
            "End": self.y.index[-1].date(),
            "R-squared": res.rsquared,
            "Adj. R-squared": res.rsquared_adj,
            "Alpha per period": a,
            "Alpha annualized": (1 + a) ** self.ppy - 1,
            "Alpha t-stat": res.tvalues["const"],
            "Alpha p-value": res.pvalues["const"],
            "F-stat p-value": float(res.f_pvalue) if res.f_pvalue is not None else np.nan,
            "AIC": res.aic,
            "BIC": res.bic,
            "Durbin-Watson": durbin_watson(resid),
            "Jarque-Bera p-value": jb_p,
            "Residual skew": skew,
            "Residual kurtosis": kurt,
            "Condition number": res.condition_number,
            "Residual vol (ann.)": resid.std(ddof=1) * np.sqrt(self.ppy),
        })

    def vif(self) -> pd.Series:
        Xc = sm.add_constant(self.X)
        vals = {c: variance_inflation_factor(Xc.to_numpy(), i) for i, c in enumerate(Xc.columns) if c != "const"}
        return pd.Series(vals, name="VIF")

    def attribution(self) -> pd.DataFrame:
        """Annualized decomposition of mean excess return: beta_k * E[f_k], alpha, residual."""
        p = self.results.params
        rows = {k: p[k] * self.X[k].mean() * self.ppy for k in self.X.columns}
        rows["Alpha"] = p["const"] * self.ppy
        total = self.y.mean() * self.ppy
        rows["Residual"] = total - sum(rows.values())  # ~0 for OLS with a constant
        out = pd.DataFrame({"contribution (ann.)": pd.Series(rows)})
        out.loc["Total excess return"] = total
        return out


def fit_factor_model(daily_returns: pd.Series, factors: pd.DataFrame, freq: str = "monthly",
                     model: str = "Carhart", cov_type: str = "HAC", hac_lags: int | None = None) -> FactorFit:
    y, X = build_design(daily_returns, factors, freq, model)
    k = X.shape[1]
    if len(y) < k + 5:
        raise ValueError(f"Only {len(y)} {freq} observations overlap with the factor data; "
                         f"need at least {k + 5}. Widen the date range or switch to daily.")
    ols = sm.OLS(y, sm.add_constant(X))
    if cov_type == "HAC":
        res = ols.fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags or newey_west_lags(len(y))})
    elif cov_type == "nonrobust":
        res = ols.fit()
    else:
        res = ols.fit(cov_type=cov_type)
    return FactorFit(model, freq, cov_type, res, y, X)


def compare_models(daily_returns: pd.Series, factors: pd.DataFrame, freq: str = "monthly",
                   cov_type: str = "HAC") -> pd.DataFrame:
    """Side-by-side CAPM vs FF3 vs Carhart: loadings (t-stats) and fit statistics."""
    cols = {}
    for name in MODELS:
        f = fit_factor_model(daily_returns, factors, freq, name, cov_type)
        ct = f.coef_table()
        s = f.summary()
        col = {}
        for row in ["Alpha"] + FACTOR_COLS:
            col[row] = f"{ct.loc[row, 'coef']:.4f} ({ct.loc[row, 't']:.2f})" if row in ct.index else ""
        col["Alpha annualized"] = f"{s['Alpha annualized']:.2%}"
        col["Adj. R-squared"] = f"{s['Adj. R-squared']:.3f}"
        col["AIC"] = f"{s['AIC']:.1f}"
        col["BIC"] = f"{s['BIC']:.1f}"
        col["Observations"] = f"{s['Observations']}"
        cols[name] = col
    return pd.DataFrame(cols)


def rolling_loadings(daily_returns: pd.Series, factors: pd.DataFrame, freq: str = "monthly",
                     window: int = 36, model: str = "Carhart") -> pd.DataFrame:
    y, X = build_design(daily_returns, factors, freq, model)
    if len(y) <= window:
        return pd.DataFrame(columns=["Alpha (ann.)"] + list(X.columns))
    res = RollingOLS(y, sm.add_constant(X), window=window).fit()
    p = res.params.rename(columns={"const": "Alpha (ann.)"})
    p["Alpha (ann.)"] = p["Alpha (ann.)"] * PERIODS_PER_YEAR[freq]
    return p.dropna(how="all")


def factor_correlations(factors: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    return factors.loc[start:end, FACTOR_COLS].corr()
