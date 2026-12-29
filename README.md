# quant-portfolio-app

A python based quantitative research app that back tests on 4-factor models and provides benchmarks and visualizations.

The app, Quant Portfolio Lab, is a Streamlit app for building stock portfolios, comparing them with benchmarks, and
running Carhart four-factor regressions and rebalancing backtests.

- **Portfolios:** enter tickers with weights or dollar amounts, pick a rebalancing rule,
  and save them by name. Saved portfolios live in `portfolios/portfolios.json`, so
  committing and pulling that file keeps them in sync on every machine.
- **Performance:** growth of $10,000 (linear or log), drawdowns, rolling Sharpe,
  volatility and beta, calendar-year returns, a risk/return scatter, a monthly
  returns heatmap, and a statistics table (CAGR, volatility, Sharpe, Sortino,
  max drawdown and its length, Calmar, VaR/CVaR, beta, CAPM alpha, tracking error,
  information ratio, up/down capture).
- **Carhart factors:** regress excess returns on Mkt-RF, SMB, HML and Mom from the
  Ken French data library. Monthly or daily, with Newey-West, HC3 or classical
  standard errors. Shows loadings with 95% intervals, a plain-English reading,
  VIFs, residual diagnostics (Durbin-Watson, Jarque-Bera, condition number),
  a return attribution waterfall, rolling loadings and rolling alpha, factor
  correlations, and a CAPM vs FF3 vs Carhart comparison.
- **Holdings:** weight drift between rebalances, turnover and trading costs,
  per-holding stats and a correlation matrix.
- **Export:** daily returns, equity curves, statistics and full regression output.

## Setup

Python 3.10 or newer.

```bash
git clone https://github.com/DaneHerrin/quant-portfolio-app.git
cd quant-portfolio-app
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. Three example portfolios are included;
pick them in the sidebar under **Portfolios to analyze**.

Use **Data source → Demo** to try everything without a network connection (or start with `QUANTAPP_DEFAULT_SOURCE=demo streamlit run app.py`). Demo
mode uses a seeded simulation with known factor loadings, so the regressions
should recover them; its numbers are not real market data.

## Data

| Data | Source | Notes |
|---|---|---|
| Prices | Yahoo Finance via `yfinance` | Adjusted closes (splits and dividends). Use Yahoo symbols, e.g. `BRK-B`. |
| Factors | [Ken French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | `F-F_Research_Data_Factors` and `F-F_Momentum_Factor`, monthly and daily. Cached for 24 hours in `~/.cache/quantapp` (set `QUANTAPP_CACHE` to change). |
| Risk-free rate | Ken French `RF` (1-month T-bill) | Or a constant rate from the sidebar. |

The French files usually lag by a month or two, so the regression window ends at
the last month the factors cover. Partial first and last months are dropped
before compounding daily returns to monthly.

## If live data won't load

Work through these in order. The data sources are checked automatically from
GitHub's servers (the **Live data check** workflow), so if that passes the
problem is on the computer or network running the app.

1. Update the packages. Yahoo changes its site often and older `yfinance`
   versions fail quietly with "possibly delisted" or empty results:
   `pip install -U -r requirements.txt`
2. Run the check from the app folder and read the HINT lines:
   `python scripts/check_data.py`
3. Certificate errors (`CERTIFICATE_VERIFY_FAILED`, `SSLError`): common on work
   networks that inspect HTTPS. The app retries with your operating system's
   certificates automatically when `truststore` is installed. You can force it
   with `QUANTAPP_SYSTEM_CERTS=1 streamlit run app.py`. On a Mac with Python from
   python.org, also run "Install Certificates.command" in the Python folder.
4. Proxy or firewall: set `HTTPS_PROXY` to your proxy's address, or try another
   network. Some work networks block finance sites outright.
5. Ken French files still won't download: put the four files listed in
   `data/french/README.md` in that folder and the app uses them without the internet.

If yfinance fails, the app tries Yahoo's chart service directly before giving up,
and a stale cached copy of the French files is used when the download fails.

## How the backtest works

- Daily returns from adjusted closes. All series are compared on the dates that
  every holding and benchmark has prices.
- Holdings drift with prices. On the last trading day of each period (monthly,
  quarterly, semiannual or annual) the book is reset to target weights after the
  close. `none` is buy and hold.
- Trading costs (bps of traded notional) come out of portfolio value on each
  rebalance. Turnover is one-way.
- Weights are rescaled to sum to 100%. Dollar amounts become starting weights.

## Project layout

```
app.py                 Streamlit front end
quantapp/data.py       Yahoo prices, Ken French parser and cache, demo data
quantapp/net.py        HTTP retries, certificate fallback, plain-English error hints
scripts/check_data.py  Tests each live data source and prints what went wrong
data/french/           Optional hand-downloaded Ken French files (used before the internet)
quantapp/portfolio.py  Portfolio model, JSON store, rebalancing engine
quantapp/metrics.py    Performance and risk statistics
quantapp/factors.py    CAPM / FF3 / Carhart regressions, rolling loadings, attribution
quantapp/charts.py     Plotly figures
portfolios/            Saved portfolios (JSON)
tests/                 pytest suite, runs offline
```

The modules have no Streamlit dependency, so they work in a notebook too:

```python
from quantapp.data import load_prices, load_factors
from quantapp.portfolio import run_backtest
from quantapp.factors import fit_factor_model
import pandas as pd

px = load_prices(["AAPL", "MSFT", "JPM"], "2015-01-01")
bt = run_backtest(px, pd.Series({"AAPL": .4, "MSFT": .4, "JPM": .2}), "quarterly")
fit = fit_factor_model(bt.returns, load_factors("monthly"), "monthly", "Carhart", "HAC")
print(fit.results.summary())
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run offline. They check the Ken French parser against sample files,
the rebalancing engine against hand-computed values, that the regression
recovers known loadings from the simulated data, and that the whole app runs.

## Using it from other devices

Clone the repo on each computer and pull before you start; commit
`portfolios/portfolios.json` after you save portfolios. To reach it from a phone
or tablet, one option is Streamlit Community Cloud, which can deploy from a
private GitHub repo (main file `app.py`). On a deployed copy, saved portfolios
reset when the app restarts unless you commit them to the repo.
