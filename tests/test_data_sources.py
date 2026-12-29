"""Offline tests for the live-data loaders: network calls are replaced with fakes."""
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import requests

from quantapp import data, net

FIX = Path(__file__).parent / "fixtures"


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(data, "FRENCH_DIR", tmp_path / "french")
    return tmp_path


def _fake_french(url, **kw):
    name = url.rsplit("/", 1)[-1].replace("_CSV.zip", ".CSV")
    return _zip(name, (FIX / name).read_text(encoding="latin-1"))


def test_french_download_and_cache(isolated, monkeypatch):
    calls = []
    monkeypatch.setattr(net, "get_bytes", lambda url, **kw: calls.append(url) or _fake_french(url))
    f = data.load_french_factors("monthly")
    assert list(f.columns) == data.ALL_FACTOR_COLS and len(f) >= 2
    n = len(calls)
    data.load_french_factors("monthly")  # second call comes from the cache
    assert len(calls) == n


def test_french_stale_cache_when_offline(isolated, monkeypatch):
    monkeypatch.setattr(net, "get_bytes", lambda url, **kw: _fake_french(url))
    data.load_french_factors("monthly")

    def down(url, **kw):
        raise requests.ConnectionError("Network is unreachable")
    monkeypatch.setattr(net, "get_bytes", down)
    assert not data.load_french_factors("monthly", refresh=True).empty


def test_french_local_folder_needs_no_network(isolated, monkeypatch):
    d = isolated / "french"
    d.mkdir()
    for name in ("F-F_Research_Data_Factors.CSV", "F-F_Momentum_Factor.CSV"):
        (d / name).write_bytes((FIX / name).read_bytes())

    def boom(url, **kw):
        raise AssertionError("should not touch the network")
    monkeypatch.setattr(net, "get_bytes", boom)
    assert not data.load_french_factors("monthly").empty


def test_french_error_explains_ssl(isolated, monkeypatch):
    def bad(url, **kw):
        raise requests.exceptions.SSLError("certificate verify failed: self-signed certificate in chain")
    monkeypatch.setattr(net, "get_bytes", bad)
    with pytest.raises(data.DataError) as e:
        data.load_french_factors("monthly")
    msg = str(e.value)
    assert "certificate" in msg and "truststore" in msg and "data" in msg


def test_french_rejects_html_page(isolated, monkeypatch):
    monkeypatch.setattr(net, "get_bytes", lambda url, **kw: b"<html><body>Blocked by policy</body></html>")
    with pytest.raises(data.DataError, match="web page"):
        data.load_french_factors("monthly")


def _chart_json(dates, closes):
    ts = [int(pd.Timestamp(d).tz_localize("America/New_York").replace(hour=9, minute=30).timestamp())
          for d in dates]
    return json.dumps({"chart": {"result": [{"timestamp": ts, "indicators": {
        "quote": [{"close": [c * 1.1 for c in closes]}], "adjclose": [{"adjclose": closes}]}}]}}).encode()


DATES = pd.bdate_range("2024-01-02", periods=30)


def test_yahoo_falls_back_to_chart_api(monkeypatch):
    monkeypatch.setattr(data, "_download_yfinance",
                        lambda t, s, e: (pd.DataFrame(), {x: "possibly delisted; no price data found" for x in t}))
    seen = []

    def fake(url, **kw):
        seen.append((url, kw["params"]))
        return _chart_json(DATES, [100 + i for i in range(len(DATES))])
    monkeypatch.setattr(net, "get_bytes", fake)
    px, problems = data.load_prices_yahoo(["spy", "brk.b"], "2024-01-01", "2024-03-31", return_errors=True)
    assert list(px.columns) == ["SPY", "BRK-B"]
    assert px.index[0] == pd.Timestamp("2024-01-02") and px.index.tz is None
    assert px["SPY"].iloc[0] == 100  # adjusted close, not raw close
    assert problems == {}
    assert any("BRK-B" in u for u, _ in seen)


def test_yahoo_keeps_yfinance_rows_and_fills_missing_ticker(monkeypatch):
    idx = pd.DatetimeIndex(DATES).tz_localize("America/New_York")
    yf_frame = pd.DataFrame({"SPY": range(len(DATES))}, index=idx, dtype=float)
    monkeypatch.setattr(data, "_download_yfinance", lambda t, s, e: (yf_frame, {"AAPL": "rate limited"}))
    monkeypatch.setattr(net, "get_bytes", lambda url, **kw: _chart_json(DATES, [5.0] * len(DATES)))
    px = data.load_prices_yahoo(["SPY", "AAPL"], "2024-01-01")
    assert px["SPY"].notna().all() and (px["AAPL"] == 5.0).all()


def test_yahoo_all_fail_gives_hint(monkeypatch):
    def yf_down(t, s, e):
        raise RuntimeError("curl: (35) TLS connect error")

    def chart_down(url, **kw):
        raise requests.ConnectionError("Failed to resolve query2.finance.yahoo.com")
    monkeypatch.setattr(data, "_download_yfinance", yf_down)
    monkeypatch.setattr(net, "get_bytes", chart_down)
    with pytest.raises(data.DataError) as e:
        data.load_prices_yahoo(["SPY"], "2024-01-01")
    assert "couldn't be reached" in str(e.value)


def test_get_bytes_retries_with_system_certs(monkeypatch):
    calls = {"n": 0}

    class Resp:
        status_code = 200
        content = b"ok"

        def raise_for_status(self):
            pass

    def fake_get(url, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.exceptions.SSLError("certificate verify failed")
        return Resp()
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setitem(net._SYSTEM_CERTS, "on", False)
    monkeypatch.setattr(net, "use_system_certificates", lambda: True)
    assert net.get_bytes("https://example.test/x", retries=1) == b"ok"
    assert calls["n"] == 2


def test_get_bytes_stops_on_404(monkeypatch):
    calls = {"n": 0}

    class Resp:
        status_code = 404
        content = b""

        def raise_for_status(self):
            raise requests.HTTPError("404 Not Found", response=self)

    monkeypatch.setattr(requests, "get", lambda url, **kw: calls.__setitem__("n", calls["n"] + 1) or Resp())
    with pytest.raises(requests.HTTPError):
        net.get_bytes("https://example.test/x", retries=3)
    assert calls["n"] == 1


@pytest.mark.parametrize("err,needle", [
    ("SSLError: CERTIFICATE_VERIFY_FAILED", "certificate"),
    ("YFRateLimitError: Too Many Requests. Rate limited.", "rate-limiting"),
    ("ProxyError: Unable to connect to proxy", "proxy"),
    ("$XYZ: possibly delisted; no price data found", "spelling"),
    ("something odd", "check_data.py"),
])
def test_explain(err, needle):
    assert needle in net.explain(err)


def test_clean_tickers():
    assert data.clean_tickers([" brk.b", "BF.B", "shop.to", "AAPL", "aapl", ""]) == ["BRK-B", "BF-B", "SHOP.TO", "AAPL"]
