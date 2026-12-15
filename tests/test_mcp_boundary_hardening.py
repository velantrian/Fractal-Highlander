"""MCP boundary: malformed client input must fail before the graph, never
be coerced into a different call, and never take the server down."""
import asyncio
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from mcp_server import server


@pytest.fixture(autouse=True)
def no_graph(monkeypatch):
    graph = AsyncMock(side_effect=AssertionError("graph must not be touched"))
    monkeypatch.setattr(server, "_get_graphiti", graph)
    monkeypatch.setattr(server, "get_instance_user_id", lambda: "owner")
    return graph


@pytest.mark.asyncio
@pytest.mark.parametrize("name,args", [
    ("memory.delete", {"uuid": "x", "hard": "false"}),   # used to mean hard=True
    ("memory.delete", {"uuid": "x", "hard": 1}),
    ("memory.delete", {"uuid": 123}),
    ("memory.delete", {"uuid": "a b"}),
    ("memory.search_knowledge", {"query": {"a": 1}}),    # used to search "{'a': 1}"
    ("memory.search_knowledge", {"query": "q", "limit": float("inf")}),  # OverflowError
    ("memory.search_knowledge", {"query": "q", "limit": True}),
    ("memory.search_knowledge", {"query": "q", "limit": "10"}),
    ("memory.search_knowledge", {"query": "q", "group_id": ["personal"]}),
    ("memory.remember", {"text": 123}),                  # used to store "123"
    ("memory.remember", {"text": "hi", "derivation": "Retelling"}),  # receipt bypass
    ("memory.remember", {"text": "hi", "derivation": "retelling "}),
    ("memory.remember", {"text": "hi", "memory_type": "owner"}),
    ("memory.remember", {"text": "hi", "source_description": "a\nb"}),
    ("memory.upload", {"text": "x" * (server.MAX_TEXT_CHARS + 1)}),
    ("memory.search_experience", {"available_tools": "bash"}),
    ("memory.search_experience", {"available_tools": ["ok", 7]}),
    ("memory.search_experience", {"mode": "SUCCESS"}),
])
async def test_malformed_calls_refused_before_graph(name, args, no_graph):
    with pytest.raises(ValueError):
        await server._tool_call(name, args)
    no_graph.assert_not_awaited()


@pytest.mark.asyncio
async def test_valid_search_still_clamps_limit(monkeypatch):
    monkeypatch.setattr(server, "_get_graphiti", AsyncMock(return_value=SimpleNamespace()))
    search = AsyncMock(return_value={"items": [], "read_receipt": None})
    monkeypatch.setattr(server, "search_knowledge_with_receipt", search)
    await server._tool_call("memory.search_knowledge", {"query": " q ", "limit": 999})
    assert search.await_args.args[1] == "q"
    assert search.await_args.kwargs["limit"] == 50


@pytest.mark.asyncio
@pytest.mark.parametrize("msg", [[1, 2], "hi", 42, None, True])
async def test_non_object_message_is_invalid_request_not_crash(msg):
    response = await server.handle(msg)
    assert response["error"]["code"] == -32600
    assert response["id"] is None


@pytest.mark.asyncio
async def test_bad_params_and_protocol_version():
    response = await server.handle({"method": "initialize", "id": 1, "params": "x"})
    assert response["error"]["code"] == -32602
    response = await server.handle(
        {"method": "initialize", "id": 2, "params": {"protocolVersion": {"x": 1}}})
    assert response["result"]["protocolVersion"] == "2024-11-05"
    assert await server.handle({"method": "notifications/initialized"}) is None


@pytest.mark.asyncio
async def test_internal_error_detail_not_leaked(monkeypatch):
    async def boom(name, args):
        raise RuntimeError("bolt://user:secret@host:7687 refused")

    monkeypatch.setattr(server, "_tool_call", boom)
    response = await server.handle(
        {"method": "tools/call", "id": 3,
         "params": {"name": "memory.search_knowledge", "arguments": {"query": "q"}}})
    assert "secret" not in response["error"]["message"]
    assert "RuntimeError" in response["error"]["message"]


@pytest.mark.asyncio
async def test_tool_timeout_is_honest(monkeypatch):
    async def slow(name, args):
        await asyncio.sleep(10)

    monkeypatch.setattr(server, "_tool_call", slow)
    monkeypatch.setenv("FRACTAL_MCP_TOOL_TIMEOUT_SECONDS", "0.01")
    response = await server.handle(
        {"method": "tools/call", "id": 4,
         "params": {"name": "memory.remember", "arguments": {"text": "hi"}}})
    assert "timed out" in response["error"]["message"]
    assert "may still complete" in response["error"]["message"]


def _feed(monkeypatch, raw: bytes):
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(raw)))


def test_oversized_frame_closes_instead_of_allocating(monkeypatch):
    _feed(monkeypatch, b"Content-Length: 999999999\r\n\r\n{}")
    assert server._read_message() is None


def test_conflicting_content_length_closes(monkeypatch):
    _feed(monkeypatch, b"Content-Length: 2\r\nContent-Length: 3\r\n\r\n{}")
    assert server._read_message() is None


def test_bad_ndjson_line_does_not_kill_stream(monkeypatch):
    good = json.dumps({"method": "ping", "id": 9}).encode()
    _feed(monkeypatch, b"\xff\xfe\n" + good + b"\n")
    assert server._read_message() == {"method": "ping", "id": 9}
