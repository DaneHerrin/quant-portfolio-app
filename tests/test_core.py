import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantapp import data, factors as fx, metrics as mx
from quantapp.portfolio import Portfolio, PortfolioStore, rebalance_flags, run_backtest

FIX = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------- Ken French parsing
def test_parse_monthly_ignores_annual_block():
    df = data.parse_french_csv((FIX / "F-F_Research_Data_Factors.CSV").read_text(), "monthly")
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 3
    assert df.index[0] == pd.Timestamp("2024-01-31")
    assert df.loc["2024-02-29", "Mkt-RF"] == pytest.approx(0.0506)


def test_parse_momentum_header_and_missing():
    df = data.parse_french_csv((FIX / "F-F_Momentum_Factor.CSV").read_text(), "monthly")
    assert list(df.columns) == ["Mom"]
    assert df["Mom"].iloc[0] == pytest.approx(0.0523)
    assert np.isnan(df["Mom"].iloc[-1])


def test_parse_daily():
    df = data.parse_french_csv((FIX / "F-F_Research_Data_Factors_daily.CSV").read_text(), "daily")
    assert len(df) == 3
    assert df.index[1] == pd.Timestamp("2024-01-03")
    assert df["RF"].iloc[0] == pytest.approx(0.00021)


# ---------------------------------------------------------------- backtest engine
def _prices():
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    rng = np.random.default_rng(0)
    r = rng.normal(0.0004, 0.015, size=(len(idx), 3))
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=["A", "B", "C"])


def test_buy_and_hold_matches_price_relatives():
    px = _prices()
    w = pd.Series({"A": 0.5, "B": 0.3, "C": 0.2})
    res = run_backtest(px, w, "none", initial=1.0)
    expected = (px / px.iloc[0] * w).sum(axis=1)
    assert np.allclose(res.equity.to_numpy(), expected.to_numpy())


def test_monthly_rebalance_resets_weights_and_costs_hurt():
    px = _prices()
    w = pd.Series({"A": 1, "B": 1, "C": 2})
    res = run_backtest(px, w, "monthly", cost_bps=0)
    flags = rebalance_flags(res.returns.index, "monthly")
    assert flags.sum() == 23  # 24 month-ends minus the final day
    assert np.allclose(res.weights[flags].to_numpy(), [0.25, 0.25, 0.5])
    costly = run_backtest(px, w, "monthly", cost_bps=25)
    assert costly.equity.iloc[-1] < res.equity.iloc[-1]
    assert costly.costs.sum() > 0


def test_missing_ticker_is_dropped():
    px = _prices()
    res = run_backtest(px, pd.Series({"A": 0.5, "ZZZ": 0.5}), "quarterly")
    assert res.dropped == ["ZZZ"]
    assert res.target["A"] == pytest.approx(1.0)


# ---------------------------------------------------------------- metrics
def test_drawdown_and_cagr():
    idx = pd.bdate_range("2020-01-01", periods=4)
    r = pd.Series([0.10, -0.50, 0.20, 0.0], index=idx)
    assert mx.drawdown(r).min() == pytest.approx(-0.5)
    s = mx.summary_stats(r)
    assert s["Total return"] == pytest.approx(1.1 * 0.5 * 1.2 - 1)


def test_beta_against_self_is_one():
    r = _prices().pct_change().dropna()
    st = mx.stats_table(r.assign(BENCH=r["A"]), 0.0, "BENCH")
    assert st.loc["Beta", "A"] == pytest.approx(1.0)
    assert st.loc["Tracking error", "A"] == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------- factor model
def test_carhart_recovers_known_loadings_daily():
    px = data.synthetic_prices(["XYZ"], "2005-01-01", "2024-12-31")
    rets = px["XYZ"].pct_change().dropna()
    fit = fx.fit_factor_model(rets, data.synthetic_factors("daily"), "daily", "Carhart", "HC3")
    truth = data.synthetic_loadings("XYZ")
    for k in data.FACTOR_COLS:
        # within 4 standard errors of the true loading
        assert abs(fit.results.params[k] - truth[k]) < 4 * fit.results.bse[k], k
    attr = fit.attribution()
    assert abs(attr.loc["Residual"].iloc[0]) < 1e-10


def test_carhart_monthly_and_rolling():
    px = data.synthetic_prices(["SPY", "ABC"], "2010-01-01", "2024-12-31")
    rets = px.pct_change().dropna()
    fac = data.synthetic_factors("monthly")
    fit = fx.fit_factor_model(rets["SPY"], fac, "monthly", "Carhart", "HAC")
    assert fit.results.params["Mkt-RF"] == pytest.approx(1.0, abs=0.05)
    assert fit.summary()["Observations"] == 180
    assert set(fit.vif().index) == set(data.FACTOR_COLS)
    roll = fx.rolling_loadings(rets["ABC"], fac, "monthly", 36)
    assert len(roll) == 180 - 35
    cmp = fx.compare_models(rets["ABC"], fac, "monthly")
    assert list(cmp.columns) == ["CAPM", "FF3", "Carhart"]


def test_partial_months_dropped():
    idx = pd.bdate_range("2020-01-15", "2020-06-10")
    r = pd.Series(0.001, index=idx)
    m = fx.to_frequency(r, "monthly")
    assert m.index[0] == pd.Timestamp("2020-02-29") and m.index[-1] == pd.Timestamp("2020-05-31")


# ---------------------------------------------------------------- storage
def test_store_roundtrip(tmp_path):
    store = PortfolioStore(tmp_path / "p.json")
    store.save(Portfolio("Test", {"aapl": 60, "MSFT": 40}, rebalance="monthly"))
    loaded = store.load()["Test"]
    assert loaded.weights()["AAPL"] == pytest.approx(0.6)
    store.delete("Test")
    assert store.load() == {}
    with pytest.raises(ValueError):
        store.save(Portfolio("Empty", {}))


def test_example_portfolios_are_valid():
    path = Path(__file__).parent.parent / "portfolios" / "portfolios.json"
    for p in json.loads(path.read_text())["portfolios"]:
        assert Portfolio.from_dict(p).weights().sum() == pytest.approx(1.0)
