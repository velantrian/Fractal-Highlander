"""MCP _read_message must not attest a mangled frame as a different one.

Probed 2026-12-17 (HOLES=10/21): header decode errors="ignore" turned
"Content-Len\\xffgth: 1\\xff2" into length 12; a 5000-digit length inside
the header cap crashed int() instead of closing; one short body read()
dropped a complete frame; cap+1 lines passed when the newline fitted
the read window, and the first header line escaped the header cap.
Malformed framing closes cleanly (None); honest frames still parse.
"""
import io
import json
import sys
from types import SimpleNamespace

import pytest

from mcp_server import server

BODY = b'{"method":"ping","id":9}'
FRAME = b"Content-Length: %d\r\n\r\n" % len(BODY) + BODY
MSG = {"method": "ping", "id": 9}


def _feed(monkeypatch, raw=None, buffer=None):
    buf = buffer if buffer is not None else io.BytesIO(raw)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=buf))
    monkeypatch.setattr(server, "_framing_mode", None)


@pytest.mark.parametrize("raw", [
    b"Content-Length: " + b"9" * 5000 + b"\r\n\r\n{}",
    b"Content-Length: " + b"0" * 5000 + b"2\r\n\r\n{}",
    b"Content-Len\xffgth: 2\r\n\r\n{}",
    b"Content-Length: \xff2\r\n\r\n{}",
    b"Content-Length: 1\xff2\r\n\r\n" + b'{"a":"1234"}',
    b"Content-Length: \x0b2\r\n\r\n{}",
    b"Content-Length\x00: 2\r\n\r\n{}",
    b"Content-Length: 999999999\r\n\r\n{}",
    b"Content-Length: 10\r\n\r\n{}",
    b"",
])
def test_malformed_frame_closes_cleanly(monkeypatch, raw):
    _feed(monkeypatch, raw)
    assert server._read_message() is None


class _ShortRead(io.BytesIO):
    def read(self, n=-1):
        return super().read(3 if n and n > 3 else n)


class _OvershootRead(io.BytesIO):
    def read(self, n=-1):
        return super().read()


class _StrReadline(io.BytesIO):
    def readline(self, n=-1):
        return super().readline(n).decode("utf-8", "replace")


def test_short_body_reads_still_parse(monkeypatch):
    _feed(monkeypatch, buffer=_ShortRead(FRAME))
    assert server._read_message() == MSG


def test_overshoot_body_read_closes(monkeypatch):
    _feed(monkeypatch, buffer=_OvershootRead(FRAME + FRAME))
    assert server._read_message() is None


def test_str_readline_closes_not_crashes(monkeypatch):
    _feed(monkeypatch, buffer=_StrReadline(FRAME))
    assert server._read_message() is None


def test_ndjson_cap_is_on_content(monkeypatch):
    monkeypatch.setattr(server, "MAX_FRAME_BYTES", 64)
    over = json.dumps({"a": "x" * 57}, separators=(",", ":")).encode()
    assert len(over) == 65
    _feed(monkeypatch, over + b"\n")
    assert server._read_message() is None
    at = json.dumps({"a": "x" * 56}, separators=(",", ":")).encode()
    assert len(at) == 64
    _feed(monkeypatch, at + b"\n")
    assert server._read_message() == {"a": "x" * 56}


def test_first_header_line_under_header_cap(monkeypatch):
    monkeypatch.setattr(server, "MAX_HEADER_LINE_BYTES", 32)
    hdr = b"Content-Length: " + b"0" * 16 + b"2"
    assert len(hdr) == 33
    _feed(monkeypatch, hdr + b"\r\n\r\n{}")
    assert server._read_message() is None


@pytest.mark.parametrize("raw,expected", [
    (FRAME, MSG),
    (BODY + b"\n", MSG),
    (b"Content-Length: 0002\r\n\r\n{}", {}),
    (b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
     + FRAME, MSG),
])
def test_honest_frames_unchanged(monkeypatch, raw, expected):
    _feed(monkeypatch, raw)
    assert server._read_message() == expected
