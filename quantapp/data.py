"""Market data: prices (Yahoo Finance via yfinance), Fama-French / Carhart factors
(Ken French data library), and a deterministic synthetic data set for offline use.

All returns are simple (not log) returns in decimal form.
"""
from __future__ import annotations

import hashlib
import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_COLS = ["Mkt-RF", "SMB", "HML", "Mom"]
ALL_FACTOR_COLS = FACTOR_COLS + ["RF"]

CACHE_DIR = Path(os.environ.get("QUANTAPP_CACHE", Path.home() / ".cache" / "quantapp"))
CACHE_TTL_SECONDS = 24 * 3600

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    ("monthly", "ff3"): "F-F_Research_Data_Factors_CSV.zip",
    ("monthly", "mom"): "F-F_Momentum_Factor_CSV.zip",
    ("daily", "ff3"): "F-F_Research_Data_Factors_daily_CSV.zip",
    ("daily", "mom"): "F-F_Momentum_Factor_daily_CSV.zip",
}


class DataError(RuntimeError):
    """Raised when market or factor data can't be loaded."""


# ---------------------------------------------------------------------------
# Ken French data library
# ---------------------------------------------------------------------------
def parse_french_csv(text: str, freq: str) -> pd.DataFrame:
    """Parse the first data block of a Ken French CSV (monthly or daily).

    The files have free-text headers, a header row that starts with a comma,
    then rows keyed by YYYYMM (monthly) or YYYYMMDD (daily). Monthly files also
    carry an annual block further down, which is ignored. Values are percent.
    """
    if freq not in ("monthly", "daily"):
        raise ValueError("freq must be 'monthly' or 'daily'")
    key_len = 6 if freq == "monthly" else 8
    header: list[str] | None = None
    rows: list[list[str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if rows:
                break
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if header is None:
            if line.lstrip().startswith(",") and len(parts) > 1:
                header = parts[1:]
            continue
        key = parts[0]
        if len(key) == key_len and key.isdigit():
            rows.append(parts[: len(header) + 1])
        elif rows:
            break
    if header is None or not rows:
        raise DataError("Could not find a data block in the Ken French file.")

    df = pd.DataFrame([r[1:] for r in rows], columns=header)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.mask(df <= -99.99)  # French's missing-value markers (-99.99, -999)
    if freq == "monthly":
        idx = pd.PeriodIndex([r[0] for r in rows], freq="M").to_timestamp(how="end").normalize()
    else:
        idx = pd.to_datetime([r[0] for r in rows], format="%Y%m%d")
    df.index = pd.DatetimeIndex(idx, name="date")
    df.columns = [c.strip() for c in df.columns]
    return df / 100.0


def _cached_download(filename: str, refresh: bool = False) -> bytes:
    import requests

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / filename
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < CACHE_TTL_SECONDS
    if fresh and not refresh:
        return path.read_bytes()
    try:
        resp = requests.get(FRENCH_BASE + filename, timeout=30)
        resp.raise_for_status()
        path.write_bytes(resp.content)
        return resp.content
    except Exception as exc:  # network down: fall back to a stale copy if we have one
        if path.exists():
            return path.read_bytes()
        raise DataError(f"Could not download {filename} from the Ken French data library: {exc}") from exc


def _read_zip_csv(blob: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        return zf.read(name).decode("latin-1")


def load_french_factors(freq: str = "monthly", refresh: bool = False) -> pd.DataFrame:
    """Carhart factors (Mkt-RF, SMB, HML, Mom) plus RF, in decimals."""
    ff3 = parse_french_csv(_read_zip_csv(_cached_download(FRENCH_FILES[(freq, "ff3")], refresh)), freq)
    mom = parse_french_csv(_read_zip_csv(_cached_download(FRENCH_FILES[(freq, "mom")], refresh)), freq)
    mom = mom.rename(columns={c: "Mom" for c in mom.columns if c.lower().startswith("mom")})
    out = ff3.join(mom[["Mom"]], how="inner")[ALL_FACTOR_COLS].dropna()
    if out.empty:
        raise DataError("Factor files loaded but had no overlapping rows.")
    return out


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def clean_tickers(tickers) -> list[str]:
    seen, out = set(), []
    for t in tickers:
        t = str(t).strip().upper()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def load_prices_yahoo(tickers, start, end=None) -> pd.DataFrame:
    """Adjusted daily closes (splits and dividends) from Yahoo Finance."""
    import yfinance as yf

    tickers = clean_tickers(tickers)
    if not tickers:
        raise DataError("No tickers given.")
    end = pd.Timestamp(end) + pd.Timedelta(days=1) if end is not None else None
    raw = yf.download(tickers, start=pd.Timestamp(start), end=end, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or raw.empty:
        raise DataError("Yahoo Finance returned no data. Check the tickers and your connection.")
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    close = close.reindex(columns=tickers)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.index.name = "date"
    return close.sort_index()


# ---------------------------------------------------------------------------
# Synthetic data (offline demo and tests)
# ---------------------------------------------------------------------------
_SYN_START, _SYN_END = "1995-01-02", "2026-12-31"
_SYN_CACHE: dict[str, pd.DataFrame] = {}


def _seed_for(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


def synthetic_daily_factors() -> pd.DataFrame:
    """A fixed, seeded daily factor history with roughly realistic moments."""
    if "factors" not in _SYN_CACHE:
        idx = pd.bdate_range(_SYN_START, _SYN_END, name="date")
        rng = np.random.default_rng(42)
        n = len(idx)
        ann_mu = np.array([0.07, 0.01, 0.02, 0.05])
        ann_vol = np.array([0.17, 0.09, 0.10, 0.14])
        corr = np.array([[1.0, 0.25, -0.10, -0.20],
                         [0.25, 1.0, 0.05, -0.05],
                         [-0.10, 0.05, 1.0, -0.30],
                         [-0.20, -0.05, -0.30, 1.0]])
        cov = np.outer(ann_vol, ann_vol) * corr / 252
        f = rng.multivariate_normal(ann_mu / 252, cov, size=n)
        df = pd.DataFrame(f, index=idx, columns=FACTOR_COLS)
        df["RF"] = 0.02 / 252
        _SYN_CACHE["factors"] = df
    return _SYN_CACHE["factors"]


def synthetic_loadings(ticker: str) -> dict[str, float]:
    """Deterministic 'true' factor loadings for a synthetic ticker."""
    t = ticker.upper()
    if t in ("SPY", "VOO", "IVV", "VTI"):
        return {"alpha": 0.0, "Mkt-RF": 1.0, "SMB": 0.0, "HML": 0.0, "Mom": 0.0, "idio": 0.01}
    rng = np.random.default_rng(_seed_for(t))
    return {
        "alpha": float(rng.normal(0.0, 0.02)),
        "Mkt-RF": float(rng.uniform(0.6, 1.4)),
        "SMB": float(rng.normal(0.1, 0.3)),
        "HML": float(rng.normal(0.0, 0.3)),
        "Mom": float(rng.normal(0.0, 0.2)),
        "idio": float(rng.uniform(0.12, 0.30)),
    }


def synthetic_prices(tickers, start, end=None) -> pd.DataFrame:
    fac = synthetic_daily_factors()
    out = {}
    for t in clean_tickers(tickers):
        b = synthetic_loadings(t)
        rng = np.random.default_rng(_seed_for("eps-" + t))
        eps = rng.normal(0.0, b["idio"] / np.sqrt(252), size=len(fac))
        r = (fac["RF"] + b["alpha"] / 252
             + sum(b[k] * fac[k] for k in FACTOR_COLS) + eps)
        out[t] = 100.0 * (1.0 + r).cumprod()
    px = pd.DataFrame(out)
    end = pd.Timestamp(end) if end is not None else px.index[-1]
    return px.loc[pd.Timestamp(start):end]


def synthetic_factors(freq: str = "monthly") -> pd.DataFrame:
    d = synthetic_daily_factors()
    if freq == "daily":
        return d.copy()
    m = (1.0 + d).resample("ME").prod() - 1.0
    m.index.name = "date"
    return m


# ---------------------------------------------------------------------------
# Front door used by the app
# ---------------------------------------------------------------------------
def load_prices(tickers, start, end=None, source: str = "yahoo") -> pd.DataFrame:
    if source == "demo":
        return synthetic_prices(tickers, start, end)
    return load_prices_yahoo(tickers, start, end)


def load_factors(freq: str = "monthly", source: str = "french", refresh: bool = False) -> pd.DataFrame:
    if source == "demo":
        return synthetic_factors(freq)
    return load_french_factors(freq, refresh=refresh)
