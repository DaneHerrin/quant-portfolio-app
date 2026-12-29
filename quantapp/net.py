"""HTTP helpers: retries, a browser-like User-Agent, the operating system's
certificate store as a fallback, and plain-English explanations of failures."""
from __future__ import annotations

import os
import ssl
import time

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")

_SYSTEM_CERTS = {"on": False}


def use_system_certificates() -> bool:
    """Trust the operating system's certificate store (needs the `truststore`
    package). Fixes CERTIFICATE_VERIFY_FAILED on networks that inspect HTTPS,
    such as many work networks, and on Pythons with no certificates set up."""
    if _SYSTEM_CERTS["on"]:
        return True
    try:
        import truststore
    except ImportError:
        return False
    truststore.inject_into_ssl()
    _SYSTEM_CERTS["on"] = True
    return True


if os.environ.get("QUANTAPP_SYSTEM_CERTS", "").lower() in ("1", "true", "yes"):
    use_system_certificates()


def explain(exc: BaseException | str) -> str:
    """A short hint on what a failure usually means and what to try."""
    text = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
    low = text.lower()
    if "certificate" in low or "ssl" in low:
        return ("The HTTPS certificate check failed. This usually means a work or school network is "
                "inspecting traffic, or Python has no certificates installed. Try "
                "`pip install -U certifi truststore`, set QUANTAPP_SYSTEM_CERTS=1, or try another network. "
                "On a Mac with Python from python.org, run 'Install Certificates.command'.")
    if "ratelimit" in low or "rate limit" in low or "too many requests" in low or " 429" in low:
        return ("Yahoo is rate-limiting this connection. Wait a few minutes, load fewer tickers at once, "
                "and make sure yfinance is current: `pip install -U yfinance`.")
    if "proxy" in low or "tunnel" in low:
        return ("A proxy refused the connection. On a work network, set HTTPS_PROXY to your proxy's "
                "address, or try another network.")
    if any(k in low for k in ("timed out", "timeout", "connection", "resolve", "getaddrinfo",
                              "name or service", "network is unreachable", "curl: (6)", "curl: (7)",
                              "curl: (28)", "curl: (35)")):
        return ("The site couldn't be reached. Check your internet connection, VPN or firewall. "
                "Work networks sometimes block finance sites.")
    if "possibly delisted" in low or "no price data" in low or "no timezone" in low or "no data" in low:
        return ("Yahoo answered with no data. Check the symbol uses Yahoo's spelling (BRK-B, not BRK.B). "
                "If every ticker fails, update yfinance: `pip install -U yfinance`.")
    if " 403" in low or " 404" in low or "forbidden" in low or "not found" in low:
        return "The site refused the request or the file moved."
    return "Run `python scripts/check_data.py` and share its output to see exactly where it fails."


def get_bytes(url: str, timeout: float = 30, retries: int = 3, params: dict | None = None) -> bytes:
    """GET a URL with retries. On a certificate failure, retry once using the
    operating system's certificate store if `truststore` is installed."""
    import requests

    last: Exception | None = None
    tried_system_certs = _SYSTEM_CERTS["on"]
    attempt = 0
    while attempt < retries:
        try:
            resp = requests.get(url, params=params, timeout=timeout,
                                headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            if resp.status_code == 429 or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code} from {url}", response=resp)
            resp.raise_for_status()
            return resp.content
        except requests.exceptions.SSLError as exc:
            last = exc
            if not tried_system_certs and use_system_certificates():
                tried_system_certs = True
                continue  # retry right away with the system store, same attempt count
            break  # more retries won't fix a certificate problem
        except requests.HTTPError as exc:
            last = exc
            code = exc.response.status_code if exc.response is not None else 0
            if code and code < 500 and code != 429:
                break
        except requests.RequestException as exc:
            last = exc
        attempt += 1
        if attempt < retries:
            time.sleep(1.5 * attempt)
    assert last is not None
    raise last


def is_ssl_error(exc: BaseException) -> bool:
    return isinstance(exc, ssl.SSLError) or "certificate" in str(exc).lower()
