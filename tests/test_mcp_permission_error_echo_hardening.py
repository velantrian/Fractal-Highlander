"""MCP error echo: only exact typed refusals return their message.

A bare PermissionError from deeper code (filesystem, driver, tool) can
carry paths or credentials; it must reach the client type-only, like any
internal error. Forged subclasses of the safe classes likewise.
"""
import json

import pytest

from core.read_receipts import ReadReceiptRejected
from mcp_server import server

SECRET = "SECRET_TOKEN_XYZ_123"


async def _call_raising(monkeypatch, exc):
    await server.handle({"method": "initialize", "id": 1, "params": {}})

    async def boom(name, arguments):
        raise exc

    monkeypatch.setattr(server, "_tool_call", boom)
    return await server.handle({
        "method": "tools/call", "id": 2,
        "params": {"name": "memory.search_knowledge", "arguments": {}},
    })


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [
    PermissionError(f"denied {SECRET} /home/private/path"),
    type("EvilPerm", (PermissionError,), {})(SECRET),
    type("EvilDenied", (server._PermissionDenied,), {})(SECRET),
    type("EvilBad", (server._BadRequest,), {})(SECRET),
    type("EvilReceipt", (ReadReceiptRejected,), {})(SECRET),
])
async def test_forged_or_bare_errors_never_echo_message(monkeypatch, exc):
    response = await _call_raising(monkeypatch, exc)
    assert SECRET not in json.dumps(response)
    assert "internal error" in response["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("exc,fragment", [
    (server._PermissionDenied("hard delete is disabled"), "hard delete"),
    (server._BadRequest("limit must be an integer"), "limit must be"),
    (ReadReceiptRejected("receipt_expired"), "receipt_expired"),
])
async def test_exact_typed_refusals_keep_their_message(monkeypatch, exc, fragment):
    response = await _call_raising(monkeypatch, exc)
    assert fragment in response["error"]["message"]


@pytest.mark.asyncio
async def test_hard_delete_refusal_is_typed_and_echoed(monkeypatch):
    monkeypatch.delenv("FRACTAL_ALLOW_HARD_DELETE", raising=False)
    monkeypatch.setattr(server, "get_instance_user_id", lambda: "owner")
    await server.handle({"method": "initialize", "id": 1, "params": {}})
    response = await server.handle({
        "method": "tools/call", "id": 2,
        "params": {"name": "memory.delete",
                   "arguments": {"uuid": "x", "hard": True}},
    })
    assert "hard delete is disabled" in response["error"]["message"]
