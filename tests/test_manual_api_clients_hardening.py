"""Guards for manual HTTP API clients (2026-12-15).

The old manual scripts posted to /chat and /upload with a stale
hard-coded user_id and no bearer token (the single-tenant API answers
401/403), imported aiohttp which is not a dependency, pip-installed
httpx at runtime, fell back to a nonexistent ``api.app``, polled an
upload job forever, and printed "✅ Working" regardless of failures --
while silently writing invented facts into the owner's real memory.
"""
import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _api_client import (  # noqa: E402
    auth_headers, bounded_int, reply_len, require_real_memory_ack,
    validated_base,
)

CLIENTS = ("manual/chat_memory_v2.py", "manual/chat_stability.py",
           "test_upload_chat_stability.py")


def _src(rel: str) -> str:
    return (SCRIPTS / rel).read_text(encoding="utf-8")


def test_validated_base_token_transport():
    assert validated_base("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    assert validated_base("https://example.com:8000") == "https://example.com:8000"
    for bad in ("http://example.com:8000", "https://user:pw@example.com",
                "ftp://127.0.0.1", "https://example.com?token=x", ""):
        with pytest.raises(RuntimeError):
            validated_base(bad)


def test_auth_headers_required_and_header_safe(monkeypatch):
    monkeypatch.delenv("FRACTAL_API_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        auth_headers()
    assert auth_headers(" abc ") == {"Authorization": "Bearer abc"}
    with pytest.raises(RuntimeError):
        auth_headers("abc\r\nX-Injected: 1")


def test_bounded_int_and_reply_len():
    assert bounded_int("5", lo=1, hi=10, name="n") == 5
    for bad in ("0", "11", "x", "1.5"):
        with pytest.raises(ValueError):
            bounded_int(bad, lo=1, hi=10, name="n")
    assert reply_len({"reply": "привет"}) == 6
    assert reply_len({"reply": 42}) == 0
    assert reply_len(None) == 0


def test_real_memory_gate_blocks_before_network():
    require_real_memory_ack(True, "x")  # no raise
    with pytest.raises(SystemExit) as exc:
        require_real_memory_ack(False, "x")
    assert exc.value.code == 2


def test_clients_share_boundary_and_never_hardcode_identity():
    for rel in CLIENTS:
        src = _src(rel)
        assert "from _api_client import" in src, rel
        assert "auth_headers()" in src and "validated_base()" in src, rel
        assert "owner_id()" in src, rel
        assert '"sergey"' not in src and "'sergey'" not in src, rel
        assert "import aiohttp" not in src, rel
        assert "--allow-real-memory" in src, rel
        assert "require_real_memory_ack" in src, rel
    upload = _src("test_upload_chat_stability.py")
    assert "pip" not in upload.replace("pip installs", "")
    assert "TestClient" not in upload.replace("TestClient fallback", "")
    assert "deadline" in upload  # polling is bounded, never while True
    assert "while True" not in upload


def test_clients_refuse_without_acknowledgement():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    env.pop("FRACTAL_API_TOKEN", None)
    for rel in CLIENTS:
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / rel)],
            capture_output=True, text=True, timeout=30, env=env)
        assert proc.returncode == 2, (rel, proc.stdout, proc.stderr)
        assert "real memory" in proc.stderr, rel


def test_clients_reject_unbounded_counts():
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [sys.executable, str(SCRIPTS / "manual/chat_stability.py"),
         "--allow-real-memory", "--parallel", "100000"],
        capture_output=True, text=True, timeout=30, env=env)
    assert proc.returncode == 2  # argparse, before any request
