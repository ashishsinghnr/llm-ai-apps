"""
certs.py — Corporate-proxy TLS helper (macOS)
=============================================
On networks that intercept TLS (corporate VPN/proxy), yfinance's HTTP client
(``curl_cffi``) rejects the connection because its bundled CA list lacks the
proxy's self-signed root:

    curl: (60) SSL certificate problem: self signed certificate in certificate chain

Fix: build one PEM bundle = ``certifi`` roots + the macOS keychain roots (which
include the corporate cert your machine already trusts), then point the HTTP
clients at it via ``CURL_CA_BUNDLE`` / ``SSL_CERT_FILE``.

Usage:
    # one-time (regenerate whenever the corporate cert rotates):
    python -m learn_mcp.certs

    # automatic: config.py calls apply() at import, so if the bundle exists and
    # you haven't already set CURL_CA_BUNDLE, the server just uses it.
"""

from __future__ import annotations

import os
import subprocess
import sys

from .config import DATA_DIR

BUNDLE_PATH = DATA_DIR / "ca-bundle.pem"

_KEYCHAINS = (
    "/Library/Keychains/System.keychain",
    "/System/Library/Keychains/SystemRootCertificates.keychain",
)


def build_bundle() -> str:
    """Write certifi roots + macOS keychain roots to BUNDLE_PATH. macOS only."""
    if sys.platform != "darwin":
        raise RuntimeError("build_bundle() supports macOS only; set CURL_CA_BUNDLE manually.")

    import certifi

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    parts = [certifi.contents()]
    for kc in _KEYCHAINS:
        try:
            parts.append(
                subprocess.run(
                    ["security", "find-certificate", "-a", "-p", kc],
                    capture_output=True, text=True, check=False,
                ).stdout
            )
        except OSError:
            continue

    BUNDLE_PATH.write_text("\n".join(p for p in parts if p))
    n = BUNDLE_PATH.read_text().count("BEGIN CERTIFICATE")
    return f"{BUNDLE_PATH} ({n} certificates)"


def apply() -> bool:
    """Point curl_cffi/httpx at BUNDLE_PATH if it exists and env isn't already set.

    Returns True if the bundle was applied. Respects a user-provided
    ``CURL_CA_BUNDLE`` (does nothing in that case).
    """
    if os.environ.get("CURL_CA_BUNDLE"):
        return False
    if not BUNDLE_PATH.exists():
        return False
    os.environ["CURL_CA_BUNDLE"] = str(BUNDLE_PATH)
    os.environ.setdefault("SSL_CERT_FILE", str(BUNDLE_PATH))
    return True


if __name__ == "__main__":
    print("Building CA bundle …")
    print("  wrote", build_bundle())
    print("  config.py will auto-apply it on the next server start.")
