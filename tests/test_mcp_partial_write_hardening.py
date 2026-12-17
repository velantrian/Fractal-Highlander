"""MCP _write must not attest a truncated frame as sent.

write() may accept only part of a frame (non-blocking/full pipe);
ignoring its return sent 3 of 102 bytes with no error in both
framings and the next frame desynchronised the stream (probed
2026-12-17). Loop to completion; zero/None/invalid returns are
OSError so run() stops instead of continuing desynced.
"""
import io
import json
import sys

import pytest

from mcp_server import server as mcp

MSG = {"jsonrpc": "2.0", "id": 1, "result": {"text": "x" * 50}}


class _Partial:
    def __init__(self, chunk=3, ret="real"):
        self.data = bytearray()
        self.chunk = chunk
        self.ret = ret
        self.flushed = False

    def write(self, data):
        n = min(self.chunk, len(data))
        if self.ret == "zero":
            return 0
        if self.ret == "none":
            return None
        self.data += bytes(data[:n])
        return {"real": n, "huge": len(data) + 100, "bool": True,
                "float": float(n), "str": str(n), "neg": -1}[self.ret]

    def flush(self):
        self.flushed = True


def _install(monkeypatch, buffer, mode):
    class _Stdout:
        pass

    fake = _Stdout()
    fake.buffer = buffer
    monkeypatch.setattr(sys, "stdout", fake)
    monkeypatch.setattr(mcp, "_framing_mode", mode)


@pytest.mark.parametrize("mode", ["ndjson", "lsp"])
@pytest.mark.parametrize("chunk", [1, 3, 17])
def test_partial_writes_complete_the_frame(monkeypatch, mode, chunk):
    buffer = _Partial(chunk=chunk)
    _install(monkeypatch, buffer, mode)
    mcp._write(MSG)
    assert buffer.flushed
    if mode == "ndjson":
        assert json.loads(bytes(buffer.data)) == MSG
    else:
        head, body = bytes(buffer.data).split(b"\r\n\r\n", 1)
        assert int(head.split(b":")[1]) == len(body)
        assert json.loads(body) == MSG


@pytest.mark.parametrize("ret", ["zero", "none", "huge", "bool",
                                 "float", "str", "neg"])
def test_invalid_write_return_is_oserror_not_silent_truncation(
        monkeypatch, ret):
    _install(monkeypatch, _Partial(chunk=10 ** 9, ret=ret), "ndjson")
    with pytest.raises(OSError):
        mcp._write(MSG)


def test_honest_buffer_unchanged(monkeypatch):
    buffer = io.BytesIO()
    _install(monkeypatch, buffer, "ndjson")
    mcp._write(MSG)
    assert json.loads(buffer.getvalue()) == MSG
