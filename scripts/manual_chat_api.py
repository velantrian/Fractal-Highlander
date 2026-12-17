#!/usr/bin/env python3
"""Manual smoke client for the local Fractal Memory HTTP API.

The bearer token must never travel over plain HTTP to a non-loopback
host, and the owner id comes from instance config, not a stale default.
/remember and /chat write into the owner's real memory, so -- like the
sibling manual clients -- running this needs --allow-real-memory.
"""
import argparse
import itertools
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _api_client import (  # noqa: E402
    auth_headers, require_real_memory_ack, validated_base,
)
from _diagnostics import (  # noqa: E402
    bounded, inert, owner_id, safe_attr, safe_type_name, safe_stderr_print,
)

_MAX_OUTBOUND_CHARS = 100_000
_MAX_REPLY_CHARS = 16_000
_MAX_FIELDS = 50


def _real_isinstance(value, types) -> bool:
    # type(), never isinstance(): a hostile __class__ property escaped
    # with the caller's secret through isinstance(data, dict).
    return issubclass(type(value), types)


def _plain_capped(value, cap: int) -> tuple[str, bool]:
    """(plain str of at most cap chars, was_truncated); never raises."""
    try:
        return str.__getitem__(value, slice(cap)), str.__len__(value) > cap
    except BaseException:  # noqa: BLE001 - dirty value attests empty
        return "", False


def _outbound(value, field: str) -> str:
    # A manual smoke client must not become a load attack on the
    # owner's own API, and truncation is said out loud, never silent.
    text, truncated = _plain_capped(value, _MAX_OUTBOUND_CHARS)
    if truncated or not _real_isinstance(value, str):
        raise ValueError(
            f"{field} must be a string of at most "
            f"{_MAX_OUTBOUND_CHARS} characters")
    return text


def _plain_payload(data) -> dict:
    """Plain bounded copy of an API reply; forged accessors never run.

    A dict subclass get() forged the attested reply, and a 1 MB reply
    string was carried whole into the terminal path.
    """
    if not _real_isinstance(data, dict):
        return {}
    out = {}
    for key, value in itertools.islice(dict.items(data), _MAX_FIELDS):
        plain_key, _ = _plain_capped(key, 128)
        if not plain_key:
            continue
        if _real_isinstance(value, str):
            out[plain_key], _ = _plain_capped(value, _MAX_REPLY_CHARS)
        elif value is None or type(value) is bool:
            out[plain_key] = value
        elif _real_isinstance(value, int) and int.bit_length(value) <= 4096:
            out[plain_key] = int.__int__(value)
        elif _real_isinstance(value, float) \
                and math.isfinite(float.__float__(value)):
            out[plain_key] = float.__float__(value)
        else:
            out[plain_key] = bounded(value)
    return out

# Kept as module globals for operator/test compatibility; the rules
# themselves live in _api_client so every manual client shares them.
API_BASE = (os.getenv("FRACTAL_API_BASE") or "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = (os.getenv("FRACTAL_API_TOKEN") or "").strip()


def _validated_base() -> str:
    return validated_base(API_BASE)


def _headers() -> dict[str, str]:
    # No truthiness on the planted global: a str subclass __bool__
    # escaped with a secret through ``API_TOKEN or None``. An empty
    # captured token still falls back to the env inside auth_headers.
    token, _ = _plain_capped(API_TOKEN, 8192)
    return auth_headers(token if token.strip() else None)


def _post(path: str, payload: dict, timeout: float) -> dict:
    import httpx

    url = f"{_validated_base()}{path}"
    headers = _headers()
    response = None
    try:
        response = httpx.post(url, headers=headers, json=payload,
                              timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except BaseException as exc:  # noqa: BLE001 - forged KI/SE+secret
        # Transport/status/JSON failures attest as one clean error;
        # the original message may embed the bearer token or secret.
        status = inert(safe_attr(locals().get("response"), "status_code"))
        raise RuntimeError(
            f"API request failed ({safe_type_name(exc)}, "
            f"status {status})") from None
    return _plain_payload(data)


def remember(text: str, memory_type: str = "personal") -> dict:
    return _post("/remember", {
        "text": _outbound(text, "text"),
        "memory_type": _outbound(memory_type, "memory_type"),
        "source_description": "manual_api_smoke", "user_id": owner_id()}, 60)


def chat(message: str) -> dict:
    return _post("/chat", {"message": _outbound(message, "message"),
                           "user_id": owner_id()}, 120)


def interactive() -> None:
    _validated_base()
    print(f"🌐 Fractal Memory manual API smoke (owner={inert(owner_id())})")
    print("/remember <text> | /chat <message> | /quit")
    while True:
        try:
            command = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not command:
            continue
        if command in {"/quit", "quit", "exit"}:
            return
        if command.startswith("/remember "):
            text = command.removeprefix("/remember ").strip()
            if text:
                print(bounded(remember(text)))
        elif command.startswith("/chat "):
            message = command.removeprefix("/chat ").strip()
            if message:
                print(inert(chat(message).get("reply"), max_len=4000))
        else:
            print("Unknown command")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allow-real-memory", action="store_true",
                        help="acknowledge writes into the owner's real memory")
    args = parser.parse_args(argv)
    require_real_memory_ack(args.allow_real_memory, "manual_chat_api")
    interactive()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # main.py mirror: genuine Ctrl-C and a forged interrupt with a
        # secret-bearing message both end here, message never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"❌ {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"❌ {safe_type_name(exc)}")
        raise SystemExit(1) from None
