"""Portfolio definitions, a JSON store, and the rebalancing backtest engine."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import clean_tickers

REBALANCE_RULES = {
    "none": None,          # buy and hold, weights drift
    "monthly": "M",
    "quarterly": "Q",
    "semiannual": "6M",
    "annual": "Y",
}

DEFAULT_STORE = Path(__file__).resolve().parent.parent / "portfolios" / "portfolios.json"


def default_store_path() -> Path:
    """Repo copy by default; set QUANTAPP_PORTFOLIOS to keep the file elsewhere."""
    return Path(os.environ.get("QUANTAPP_PORTFOLIOS", DEFAULT_STORE))


@dataclass
class Portfolio:
    name: str
    holdings: dict[str, float]               # ticker -> weight or dollar amount
    mode: str = "weight"                     # "weight" or "amount"
    rebalance: str = "quarterly"
    notes: str = ""
    updated: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def weights(self) -> pd.Series:
        """Target weights, normalized to sum to 1."""
        s = pd.Series({t.strip().upper(): float(v) for t, v in self.holdings.items()
                       if str(t).strip() and v is not None and not np.isnan(float(v))}, dtype=float)
        s = s[s != 0]
        if s.empty:
            raise ValueError(f"Portfolio '{self.name}' has no holdings.")
        total = s.sum()
        if total <= 0:
            raise ValueError(f"Portfolio '{self.name}': weights must add up to a positive number.")
        return s / total

    @property
    def tickers(self) -> list[str]:
        return clean_tickers(self.holdings.keys())

    @classmethod
    def from_dict(cls, d: dict) -> "Portfolio":
        return cls(**{k: d[k] for k in ("name", "holdings", "mode", "rebalance", "notes", "updated") if k in d})


class PortfolioStore:
    """Saved portfolios in one JSON file. Kept in the repo by default so that
    committing and pulling syncs them across machines."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else default_store_path()

    def load(self) -> dict[str, Portfolio]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text() or "{}")
        return {p["name"]: Portfolio.from_dict(p) for p in data.get("portfolios", [])}

    def _write(self, ports: dict[str, Portfolio]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"portfolios": [asdict(p) for p in sorted(ports.values(), key=lambda p: p.name.lower())]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.path)

    def save(self, portfolio: Portfolio) -> None:
        portfolio.weights()  # validates
        ports = self.load()
        portfolio.updated = datetime.now(timezone.utc).isoformat(timespec="seconds")
        ports[portfolio.name] = portfolio
        self._write(ports)

    def delete(self, name: str) -> None:
        ports = self.load()
        ports.pop(name, None)
        self._write(ports)


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------
@dataclass
class BacktestResult:
    name: str
    equity: pd.Series         # portfolio value, starting at `initial` on the first date
    returns: pd.Series        # daily simple returns (net of costs)
    weights: pd.DataFrame     # end-of-day weights after any rebalance
    turnover: pd.Series       # one-way turnover on rebalance days
    costs: pd.Series          # dollar costs on rebalance days
    target: pd.Series         # target weights
    rebalance: str
    dropped: list[str]        # tickers without usable prices


def rebalance_flags(index: pd.DatetimeIndex, rule: str) -> np.ndarray:
    """True on the last trading day of each period (rebalance after that close)."""
    code = REBALANCE_RULES[rule]
    if code is None:
        return np.zeros(len(index), dtype=bool)
    if code == "6M":
        periods = pd.Series(index.year * 2 + (index.month - 1) // 6, index=index)
    else:
        periods = pd.Series(index.to_period(code).astype(str), index=index)
    flags = np.array(periods != periods.shift(-1), dtype=bool)
    flags[-1] = False  # nothing to rebalance into after the last day
    return flags


def run_backtest(prices: pd.DataFrame, target: pd.Series, rebalance: str = "quarterly",
                 cost_bps: float = 0.0, initial: float = 10_000.0, name: str = "Portfolio") -> BacktestResult:
    """Simulate a portfolio held at `target` weights and reset to them on schedule.

    Holdings drift with prices between rebalances. On a rebalance day, trades
    bring the book back to target after the close; costs are charged on the
    traded notional at `cost_bps` and come out of portfolio value.
    """
    if rebalance not in REBALANCE_RULES:
        raise ValueError(f"Unknown rebalance rule '{rebalance}'.")
    target = target.copy()
    target.index = [t.upper() for t in target.index]
    available = [t for t in target.index if t in prices.columns and prices[t].notna().any()]
    dropped = [t for t in target.index if t not in available]
    if not available:
        raise ValueError(f"{name}: no price data for any holding.")
    w = target[available] / target[available].sum()

    px = prices[available].dropna(how="any")
    if len(px) < 3:
        raise ValueError(f"{name}: fewer than 3 days where every holding has a price.")
    rets = px.pct_change().iloc[1:]
    flags = rebalance_flags(rets.index, rebalance)

    R = rets.to_numpy()
    wv = w.to_numpy()
    n, k = R.shape
    values = wv * initial
    eq = np.empty(n)
    W = np.empty((n, k))
    turnover = np.zeros(n)
    costs = np.zeros(n)
    c = cost_bps / 1e4
    for i in range(n):
        values = values * (1.0 + R[i])
        total = values.sum()
        if flags[i]:
            traded = np.abs(wv * total - values).sum()
            cost = traded * c
            total -= cost
            turnover[i] = traded / (2.0 * (total + cost)) if total + cost else 0.0
            costs[i] = cost
            values = wv * total
        eq[i] = total
        W[i] = values / total if total else np.nan

    idx = rets.index
    equity = pd.concat([pd.Series([initial], index=[px.index[0]]), pd.Series(eq, index=idx)])
    equity.name = name
    returns = equity.pct_change().iloc[1:].rename(name)
    return BacktestResult(
        name=name,
        equity=equity,
        returns=returns,
        weights=pd.DataFrame(W, index=idx, columns=available),
        turnover=pd.Series(turnover, index=idx, name=name),
        costs=pd.Series(costs, index=idx, name=name),
        target=w,
        rebalance=rebalance,
        dropped=dropped,
    )


def benchmark_backtest(prices: pd.DataFrame, ticker: str, initial: float = 10_000.0) -> BacktestResult:
    return run_backtest(prices, pd.Series({ticker: 1.0}), rebalance="none", initial=initial, name=ticker)


def align_results(results: list[BacktestResult], initial: float = 10_000.0) -> pd.DataFrame:
    """Daily returns of several results on their common dates (inner join)."""
    df = pd.concat([r.returns for r in results], axis=1, join="inner").dropna()
    return df
