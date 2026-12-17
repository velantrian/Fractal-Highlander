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
import unicodedata
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, owner_id, safe_stderr_print, safe_type_name  # noqa: E402,F401  (re-exported)

_LOOPBACK = {"127.0.0.1", "localhost", "::1"}
DEFAULT_BASE = "http://127.0.0.1:8000"


def _real_isinstance(value, types) -> bool:
    # isinstance() consults __class__: a hostile property escaped with
    # the caller's secret (or KeyboardInterrupt/SystemExit), and a
    # __class__=str/dict spoof crashed the unbound base reads below
    # with a raw TypeError. type() never consults __class__; honest
    # subclasses still pass and are read through the base class.
    return issubclass(type(value), types)


def _plain(value, field: str) -> str:
    # Read stored characters through the base class: a str subclass
    # overriding strip() attested an evil stored value as loopback/clean.
    if not _real_isinstance(value, str):
        raise RuntimeError(f"{field} must be a string")
    return str.__getitem__(value, slice(None))


# Mc viramas / blank glyphs mint a twin host ("exam"+U+A9C0+"ple.com")
# that would receive the bearer token beside the honest spelling.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mirror of core.text_utils.MC_VIRAMA_GLYPHS (16): this module is
# standalone (no core import), so the set is copied in full and
# pinned by tests/test_mc_virama_outer_layers_hardening.py.
_MC_VIRAMAS = frozenset(
    "\ua953\ua9c0\u1b44\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"
)

def validated_base(base: str | None = None) -> str:
    """Return a safe API base URL or raise before any request is made."""
    raw = _plain(base if base is not None
                 else os.getenv("FRACTAL_API_BASE") or DEFAULT_BASE,
                 "FRACTAL_API_BASE").strip().rstrip("/")
    if len(raw) > 2048 or any(
            ord(ch) < 0x21 or ord(ch) == 0x7F or ch == "\\"
            or 0x80 <= ord(ch) <= 0x9F or ord(ch) in
            {0x00AD, 0x061C, 0x180E, 0x200B, 0x200E, 0x200F, 0x2028,
             0x2029, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2060,
             0xFEFF} or 0xE000 <= ord(ch) <= 0xF8FF
            or ch in _MC_VIRAMAS or ch in _BLANK_GLYPHS or ch in _FORMAT_MN
            or unicodedata.category(ch) in {"Me", "Co", "Cn", "Cf"}
            or "\ufe00" <= ch <= "\ufe0f"
            or "\U000e0100" <= ch <= "\U000e01ef" for ch in raw):
        raise RuntimeError("FRACTAL_API_BASE must be an http(s) URL")
    parsed = urlparse(raw)
    try:
        port = parsed.port
    except ValueError:
        raise RuntimeError("FRACTAL_API_BASE must be an http(s) URL") from None
    if port is not None and not 1 <= port <= 65535:
        raise RuntimeError("FRACTAL_API_BASE must be an http(s) URL")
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
    raw = _plain(token if token is not None
                 else os.getenv("FRACTAL_API_TOKEN") or "",
                 "FRACTAL_API_TOKEN").strip()
    if not raw:
        raise RuntimeError("FRACTAL_API_TOKEN is required")
    # ASCII printable only, capped: U+2028/NEL/NBSP/private-use passed
    # the old control check and are header-line twins downstream; a
    # 100k token is a templating accident, not a credential.
    if len(raw) > 4096 or any(not 0x21 <= ord(ch) <= 0x7E for ch in raw):
        raise RuntimeError("FRACTAL_API_TOKEN must be a single header-safe line")
    return {"Authorization": f"Bearer {raw}"}


def require_real_memory_ack(allowed: bool, what: str) -> None:
    """Gate: manual runs persist into the owner's memory, never silently."""
    # Exact True only: the truthy string "false" (an env/argparse
    # accident) passed this gate and wrote into real memory.
    if allowed is not True:
        safe_stderr_print(f"Refusing to run: {inert(what)} writes into the owner's "
            "real memory. Re-run with --allow-real-memory if that is "
            "intended.")
        raise SystemExit(2)


def bounded_int(value: str, *, lo: int, hi: int, name: str) -> int:
    """argparse type: a manual load script must not become a load attack."""
    if type(lo) is not int or type(hi) is not int:
        raise ValueError(f"{name} must be an integer {lo}..{hi}")
    # ASCII digits only, capped: int() also accepts "5_0", non-ASCII
    # digits and 100k-digit strings -- none is an operator count.
    if not _real_isinstance(value, str):
        raise ValueError(f"{name} must be an integer {lo}..{hi}")
    text = str.__getitem__(value, slice(None)).strip()
    if not text or len(text) > 18 or not text.isascii() \
            or not text.lstrip("-").isdigit():
        raise ValueError(f"{name} must be an integer {lo}..{hi}")
    number = int(text)
    if not lo <= number <= hi:
        raise ValueError(f"{name} must be {lo}..{hi}")
    return number


def reply_len(payload: object) -> int:
    """Length of a chat reply without printing the reply itself."""
    if _real_isinstance(payload, dict):
        # Base-class get/len: a dict subclass get() lie crashed here,
        # a str subclass __len__ lie attested 999999 reply chars.
        reply = dict.get(payload, "reply")
        if _real_isinstance(reply, str):
            return str.__len__(reply)
    return 0
