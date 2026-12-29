"""Try each live data source and print exactly what happens.

Run from the app folder:  python scripts/check_data.py
Paste the output into a message if something fails.
"""
import os
import platform
import sys
import traceback
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
print("Python", sys.version.split()[0], platform.platform())
for pkg in ["yfinance", "curl_cffi", "requests", "pandas", "numpy", "certifi", "urllib3", "truststore"]:
    try:
        print(f"{pkg:10s}", metadata.version(pkg))
    except metadata.PackageNotFoundError:
        print(f"{pkg:10s}", "not installed")
for var in ["HTTPS_PROXY", "HTTP_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
            "QUANTAPP_SYSTEM_CERTS"]:
    if os.environ.get(var) or os.environ.get(var.lower()):
        print(f"{var} is set")

from quantapp import data, net  # noqa: E402

failures = 0


def attempt(label, fn):
    global failures
    print(f"\n== {label}")
    try:
        out = fn()
        print("OK", out.shape, "from", out.index.min().date(), "to", out.index.max().date())
        print(out.tail(3).to_string())
    except Exception as exc:
        failures += 1
        traceback.print_exc()
        print("HINT:", net.explain(exc))


attempt("Ken French monthly", lambda: data.load_french_factors("monthly", refresh=True))
attempt("Ken French daily", lambda: data.load_french_factors("daily", refresh=True))
def yfinance_only():
    df = data._download_yfinance(["SPY", "AAPL"], "2024-01-01", None)[0].dropna(how="all")
    if df.empty:
        raise data.DataError("yfinance returned no prices. Its own errors: "
                             f"{data._yf_errors() or 'none reported (it often fails silently)'}")
    return df


attempt("Yahoo via yfinance", yfinance_only)
attempt("Yahoo direct (fallback)", lambda: data._download_yahoo_chart("SPY", "2024-01-01", None).to_frame())
attempt("Yahoo as the app loads it (SPY AAPL BRK-B)",
        lambda: data.load_prices_yahoo(["SPY", "AAPL", "BRK-B"], "2020-01-01"))

print("\nAll sources OK." if not failures else f"\n{failures} check(s) failed. See the HINT lines above.")

sys.exit(1 if failures else 0)
