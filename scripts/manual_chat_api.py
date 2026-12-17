#!/usr/bin/env python3
"""Manual smoke client for the local Fractal Memory HTTP API.

The bearer token must never travel over plain HTTP to a non-loopback
host, and the owner id comes from instance config, not a stale default.
/remember and /chat write into the owner's real memory, so -- like the
sibling manual clients -- running this needs --allow-real-memory.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _api_client import (  # noqa: E402
    auth_headers, require_real_memory_ack, validated_base,
)
from _diagnostics import bounded, inert, owner_id, safe_type_name  # noqa: E402

# Kept as module globals for operator/test compatibility; the rules
# themselves live in _api_client so every manual client shares them.
API_BASE = (os.getenv("FRACTAL_API_BASE") or "http://127.0.0.1:8000").rstrip("/")
API_TOKEN = (os.getenv("FRACTAL_API_TOKEN") or "").strip()


def _validated_base() -> str:
    return validated_base(API_BASE)


def _headers() -> dict[str, str]:
    return auth_headers(API_TOKEN or None)


def _post(path: str, payload: dict, timeout: float) -> dict:
    import httpx

    response = httpx.post(f"{_validated_base()}{path}", headers=_headers(),
                          json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def remember(text: str, memory_type: str = "personal") -> dict:
    return _post("/remember", {
        "text": text, "memory_type": memory_type,
        "source_description": "manual_api_smoke", "user_id": owner_id()}, 60)


def chat(message: str) -> dict:
    return _post("/chat", {"message": message, "user_id": owner_id()}, 120)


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
    except Exception as exc:  # noqa: BLE001 - error text may embed the URL/token path
        print(f"❌ {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
