"""Try each live data source and print exactly what happens."""
import platform
import sys
import traceback
from importlib import metadata

sys.path.insert(0, ".")
print("Python", sys.version.split()[0], platform.platform())
for pkg in ["yfinance", "curl_cffi", "requests", "pandas", "numpy", "certifi", "urllib3"]:
    try:
        print(f"{pkg:10s}", metadata.version(pkg))
    except metadata.PackageNotFoundError:
        print(f"{pkg:10s}", "not installed")

from quantapp import data  # noqa: E402

def attempt(label, fn):
    print(f"\n== {label}")
    try:
        out = fn()
        print("OK", out.shape, "from", out.index.min().date(), "to", out.index.max().date())
        print(out.tail(3))
    except Exception:
        traceback.print_exc()

attempt("Ken French monthly", lambda: data.load_french_factors("monthly", refresh=True))
attempt("Ken French daily", lambda: data.load_french_factors("daily", refresh=True))
attempt("Yahoo SPY AAPL BRK-B", lambda: data.load_prices_yahoo(["SPY", "AAPL", "BRK-B"], "2020-01-01"))
