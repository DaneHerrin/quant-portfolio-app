"""End-to-end run of the Streamlit app on the offline demo data."""
import shutil
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parent.parent


@pytest.fixture
def app(tmp_path, monkeypatch):
    shutil.copy(ROOT / "portfolios" / "portfolios.json", tmp_path / "p.json")
    monkeypatch.setenv("QUANTAPP_PORTFOLIOS", str(tmp_path / "p.json"))
    monkeypatch.setenv("QUANTAPP_DEFAULT_SOURCE", "demo")  # keep tests off the network
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert at.sidebar.radio[0].value.startswith("Demo")
    return at


def test_app_runs_demo_end_to_end(app):
    assert not app.exception, app.exception
    assert app.error == [] or all("factor" not in e.value for e in app.error)
    # growth, drawdown, rolling Sharpe/vol/beta, annual, scatter, heatmap, coef, attribution, rolling...
    assert len(app.get("plotly_chart")) >= 12
    assert any("Market beta is" in m.value for m in app.markdown)


def test_app_daily_regression_and_constant_rf(app):
    app.sidebar.radio[2].set_value("daily").run()
    app.sidebar.radio[1].set_value("Constant").run()
    assert not app.exception, app.exception


def test_app_saves_a_portfolio(app, tmp_path):
    import json
    app.selectbox[0].set_value("60/40 classic").run()
    app.text_input[0].set_value("My picks").run()
    next(b for b in app.button if b.label == "Save portfolio").click().run()
    assert not app.exception
    saved = json.loads((tmp_path / "p.json").read_text())["portfolios"]
    mine = next(p for p in saved if p["name"] == "My picks")
    assert mine["holdings"] == {"VTI": 60, "BND": 40}


def test_live_mode_without_network_fails_cleanly(tmp_path, monkeypatch):
    """With no network, the app should show an error, not crash."""
    import streamlit as st
    import quantapp.data as d

    st.cache_data.clear()  # don't reuse prices cached by an earlier test

    def boom(*a, **k):
        raise d.DataError("offline")
    monkeypatch.setattr(d, "load_prices_yahoo", boom)
    shutil.copy(ROOT / "portfolios" / "portfolios.json", tmp_path / "p.json")
    monkeypatch.setenv("QUANTAPP_PORTFOLIOS", str(tmp_path / "p.json"))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("offline" in e.value for e in at.error)
