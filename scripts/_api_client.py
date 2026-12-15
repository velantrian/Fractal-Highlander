"""Shared HTTP boundary for manual Fractal Memory API scripts.

One place owns the rules every manual client must obey, so they cannot
drift apart again:

* the bearer token never travels over plain HTTP to a non-loopback host,
  and never inside a URL with embedded credentials;
* the token is required (the API fails closed without one) and must be a
  single header-safe line;
* the owner id comes from instance config -- the API is single-tenant,
  so a stale hard-coded ``user_id`` only earns a 403;
* manual scripts write into the owner's real memory (``/chat`` persists,
  ``/upload`` ingests), so running one needs an explicit
  ``--allow-real-memory`` acknowledgement before any network call.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, owner_id  # noqa: E402,F401  (re-exported)

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
DEFAULT_BASE = "http://127.0.0.1:8000"


def validated_base(base: str | None = None) -> str:
    """Return a safe API base URL or raise before any request is made."""
    raw = (base if base is not None
           else os.getenv("FRACTAL_API_BASE") or DEFAULT_BASE).strip().rstrip("/")
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise RuntimeError("FRACTAL_API_BASE must be an http(s) URL")
    if parsed.username or parsed.password:
        raise RuntimeError("FRACTAL_API_BASE must not embed credentials")
    if parsed.query or parsed.fragment:
        raise RuntimeError("FRACTAL_API_BASE must not carry a query or fragment")
    if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK:
        raise RuntimeError(
            "refusing to send the API token over plain HTTP to a non-loopback host")
    return raw


def auth_headers(token: str | None = None) -> dict[str, str]:
    raw = (token if token is not None
           else os.getenv("FRACTAL_API_TOKEN") or "").strip()
    if not raw:
        raise RuntimeError("FRACTAL_API_TOKEN is required")
    if any(ord(ch) < 0x21 or ord(ch) == 0x7F for ch in raw):
        raise RuntimeError("FRACTAL_API_TOKEN must be a single header-safe line")
    return {"Authorization": f"Bearer {raw}"}


def require_real_memory_ack(allowed: bool, what: str) -> None:
    """Gate: manual runs persist into the owner's memory, never silently."""
    if not allowed:
        print(
            f"Refusing to run: {what} writes into the owner's real memory. "
            "Re-run with --allow-real-memory if that is intended.",
            file=sys.stderr)
        raise SystemExit(2)


def bounded_int(value: str, *, lo: int, hi: int, name: str) -> int:
    """argparse type: a manual load script must not become a load attack."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be an integer {lo}..{hi}") from None
    if not lo <= number <= hi:
        raise ValueError(f"{name} must be {lo}..{hi}")
    return number


def reply_len(payload: object) -> int:
    """Length of a chat reply without printing the reply itself."""
    if isinstance(payload, dict) and isinstance(payload.get("reply"), str):
        return len(payload["reply"])
    return 0
