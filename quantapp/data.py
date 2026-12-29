"""Market data: prices (Yahoo Finance via yfinance), Fama-French / Carhart factors
(Ken French data library), and a deterministic synthetic data set for offline use.

All returns are simple (not log) returns in decimal form.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import net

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


FRENCH_DIR = Path(os.environ.get("QUANTAPP_FRENCH_DIR", Path(__file__).resolve().parent.parent / "data" / "french"))


def _local_french_file(filename: str) -> bytes | None:
    """A copy of a French file you downloaded yourself: the .zip as published,
    or the .csv inside it, in data/french/ (or QUANTAPP_FRENCH_DIR)."""
    stem = filename[: -len("_CSV.zip")]
    for cand in (filename, stem + ".CSV", stem + ".csv", stem.lower() + ".csv"):
        path = FRENCH_DIR / cand
        if path.exists():
            return path.read_bytes()
    return None


def _cached_download(filename: str, refresh: bool = False) -> bytes:
    local = _local_french_file(filename)
    if local is not None:
        return local
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / filename
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < CACHE_TTL_SECONDS
    if fresh and not refresh:
        return path.read_bytes()
    try:
        blob = net.get_bytes(FRENCH_BASE + filename, timeout=60)
        _read_zip_csv(blob)  # make sure it is a real zip, not an error or login page
        path.write_bytes(blob)
        return blob
    except Exception as exc:  # network down: fall back to a stale copy if we have one
        if path.exists():
            return path.read_bytes()
        raise DataError(
            f"Couldn't download {filename} from the Ken French data library ({type(exc).__name__}: {exc}). "
            f"{net.explain(exc)} You can also download the file from the data library yourself and put it "
            f"in {FRENCH_DIR}."
        ) from exc


def _read_zip_csv(blob: bytes) -> str:
    if blob[:2] != b"PK":  # a plain CSV dropped in data/french, or an HTML page
        text = blob.decode("latin-1")
        if "<html" in text[:500].lower():
            raise DataError("Got a web page instead of the factor file.")
        return text
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
        if name is None:
            raise DataError("The factor zip file had no CSV inside.")
        return zf.read(name).decode("latin-1")


def load_french_factors(freq: str = "monthly", refresh: bool = False) -> pd.DataFrame:
    """Carhart factors (Mkt-RF, SMB, HML, Mom) plus RF, in decimals."""
    ff3 = parse_french_csv(_read_zip_csv(_cached_download(FRENCH_FILES[(freq, "ff3")], refresh)), freq)
    mom = parse_french_csv(_read_zip_csv(_cached_download(FRENCH_FILES[(freq, "mom")], refresh)), freq)
    mom = mom.rename(columns={c: "Mom" for c in mom.columns if c.lower().startswith("mom")})
    missing = [c for c in ("Mkt-RF", "SMB", "HML", "RF") if c not in ff3.columns]
    if missing or "Mom" not in mom.columns:
        raise DataError(f"The Ken French files didn't have the expected columns (missing {missing or ['Mom']}).")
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
        if re.fullmatch(r"[A-Z]+\.[A-Z]", t):  # share class: BRK.B is BRK-B on Yahoo
            t = t.replace(".", "-")
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _yf_errors() -> dict[str, str]:
    """Per-ticker error messages yfinance collected during its last download."""
    try:
        from yfinance import shared
        return {str(k).upper(): str(v) for k, v in getattr(shared, "_ERRORS", {}).items()}
    except Exception:
        return {}


def _download_yfinance(tickers: list[str], start, end) -> tuple[pd.DataFrame, dict[str, str]]:
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False,
                      threads=len(tickers) <= 8, timeout=30)
    errors = _yf_errors()
    if raw is None or raw.empty:
        return pd.DataFrame(), errors
    if isinstance(raw.columns, pd.MultiIndex):
        lvl = "Close" if "Close" in raw.columns.get_level_values(0) else None
        close = raw[lvl] if lvl else raw.xs("Close", axis=1, level=1)
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    close.columns = [str(c).upper() for c in close.columns]
    return close, errors


def _download_yahoo_chart(ticker: str, start, end) -> pd.Series:
    """Fallback: Yahoo's public chart endpoint over plain HTTPS (no yfinance).
    Returns dividend- and split-adjusted closes."""
    import json

    def _utc(x) -> int:
        ts = pd.Timestamp(x)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return int(ts.timestamp())

    p1 = _utc(start)
    p2 = _utc(end) if end is not None else int(time.time()) + 86400
    last: Exception | None = None
    for host in ("query2.finance.yahoo.com", "query1.finance.yahoo.com"):
        try:
            blob = net.get_bytes(f"https://{host}/v8/finance/chart/{ticker}", timeout=30, retries=2,
                                 params={"period1": p1, "period2": p2, "interval": "1d",
                                         "events": "div,splits", "includeAdjustedClose": "true"})
            res = json.loads(blob)["chart"]["result"][0]
            ts = res.get("timestamp") or []
            ind = res["indicators"]
            adj = (ind.get("adjclose") or [{}])[0].get("adjclose") or ind["quote"][0]["close"]
            idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(None).normalize()
            return pd.Series(adj, index=idx, name=ticker, dtype=float).groupby(level=0).last()
        except Exception as exc:
            last = exc
    raise DataError(f"{ticker}: {type(last).__name__}: {last}")


def _naive_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Time-zone-free, date-only, sorted, de-duplicated index."""
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_prices_yahoo(tickers, start, end=None, return_errors: bool = False):
    """Adjusted daily closes (splits and dividends) from Yahoo Finance.

    Tries yfinance first, then Yahoo's chart endpoint directly for any ticker
    yfinance couldn't fetch (yfinance breaks whenever Yahoo changes its site,
    and an outdated copy fails silently with 'possibly delisted').
    """
    tickers = clean_tickers(tickers)
    if not tickers:
        raise DataError("No tickers given.")
    start = pd.Timestamp(start)
    end_excl = pd.Timestamp(end) + pd.Timedelta(days=1) if end is not None else None

    problems: dict[str, str] = {}
    try:
        close, problems = _download_yfinance(tickers, start, end_excl)
    except Exception as exc:  # import failure, network, rate limit...
        close = pd.DataFrame()
        problems = {t: f"{type(exc).__name__}: {exc}" for t in tickers}
    close = _naive_daily(close.reindex(columns=tickers)) if not close.empty else pd.DataFrame(columns=tickers)

    for t in tickers:
        if t in close.columns and close[t].notna().sum() >= 3:
            problems.pop(t, None)
            continue
        try:
            s = _download_yahoo_chart(t, start, end_excl)
            close = close.reindex(close.index.union(s.index)) if not close.empty else pd.DataFrame(index=s.index)
            close[t] = s.reindex(close.index)
            problems.pop(t, None)
        except Exception as exc:
            problems[t] = problems.get(t) or str(exc)
            problems[t] += f" | fallback: {exc}" if str(exc) not in problems[t] else ""

    close = _naive_daily(close.reindex(columns=tickers))
    close = close.loc[start:(end_excl - pd.Timedelta(days=1)) if end_excl is not None else None]
    close.index.name = "date"

    if close.dropna(how="all").empty:
        first = next(iter(problems.values()), "no data returned")
        raise DataError(f"Yahoo Finance returned no prices for {', '.join(tickers)}. First error: {first}. "
                        f"{net.explain(first)}")
    return (close, problems) if return_errors else close

# ---------------------------------------------------------------------------
# Synthetic data (offline demo and tests)
# ---------------------------------------------------------------------------
_SYN_START, _SYN_END = "1995-01-02", "2035-12-31"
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
