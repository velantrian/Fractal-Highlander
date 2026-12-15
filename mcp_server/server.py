from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import unicodedata
from dataclasses import dataclass
from typing import Any

from core import get_graphiti_client
from core.instance import get_instance_user_id
from core.memory_ops import MemoryOps, clear_recent_memories
from core.conversation_buffer import clear_user_buffer
from core.erasure_guard import erase_node
from experience.retrieval import get_antipatterns, get_success_patterns
from knowledge.ingest import ingest_text_document, resolve_group_id
from core.read_receipts import ReadReceiptRejected, VerifiedReceipt, verify_read_receipt
from knowledge.retrieval import search_knowledge_with_receipt


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]


TOOLS: list[Tool] = [
    Tool(
        name="memory.search_knowledge",
        description="Поиск по shared Knowledge Memory.",
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "maxLength": 10000},
                "limit": {"type": "integer", "default": 10, "minimum": 1, "maximum": 50},
                "group_id": {"type": ["string", "null"], "default": None},
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="memory.search_experience",
        description="Поиск success patterns или antipatterns в Experience Memory.",
        input_schema={
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["success", "antipatterns"], "default": "success"},
                "task_type": {"type": ["string", "null"], "default": None},
                "context_hash": {"type": ["string", "null"], "default": None},
                "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": 50},
                "available_tools": {
                    "type": ["array", "null"],
                    "items": {"type": "string", "maxLength": 512},
                    "maxItems": 500,
                    "default": None,
                    "description": "Optional target-environment tool set used to fail closed on inapplicable success patterns.",
                },
                "forbidden_tools": {
                    "type": ["array", "null"],
                    "items": {"type": "string", "maxLength": 512},
                    "maxItems": 500,
                    "default": None,
                    "description": "Optional target-environment deny-list for success-pattern reuse.",
                },
            },
        },
    ),
    Tool(
        name="memory.remember",
        description="Добавить неавторитетный текст AI-агента в память экземпляра FRACTAL_USER_ID.",
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "maxLength": 1000000},
                "source_description": {"type": "string", "maxLength": 200, "default": "mcp_remember"},
                "derivation": {
                    "type": ["string", "null"],
                    "enum": ["retelling", None],
                    "default": None,
                    "description": "Declare the text a retelling of memory you read; derived_from is then required.",
                },
                "derived_from": {
                    "type": ["object", "null"],
                    "default": None,
                    "properties": {
                        "receipt_id": {"type": "string", "description": "read_receipt.receipt_id from memory.search_knowledge"},
                        "source_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 50},
                    },
                    "required": ["receipt_id", "source_ids"],
                    "description": "The server-issued read receipt and the delivered source uuids this text is derived from.",
                },
                "memory_type": {
                    "type": ["string", "null"],
                    "enum": ["personal", "project", "knowledge", "experience", None],
                    "default": None,
                },
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="memory.upload",
        description="Загрузить документ AI-агента в память экземпляра FRACTAL_USER_ID.",
        input_schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "maxLength": 1000000},
                "source_description": {"type": "string", "maxLength": 200, "default": "mcp_upload"},
                "derivation": {
                    "type": ["string", "null"],
                    "enum": ["retelling", None],
                    "default": None,
                    "description": "Declare the text a retelling of memory you read; derived_from is then required.",
                },
                "derived_from": {
                    "type": ["object", "null"],
                    "default": None,
                    "properties": {
                        "receipt_id": {"type": "string", "description": "read_receipt.receipt_id from memory.search_knowledge"},
                        "source_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 50},
                    },
                    "required": ["receipt_id", "source_ids"],
                    "description": "The server-issued read receipt and the delivered source uuids this text is derived from.",
                },
                "memory_type": {
                    "type": "string",
                    "enum": ["personal", "project", "knowledge", "experience"],
                    "default": "knowledge",
                },
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="memory.delete",
        description="Soft-delete узла по uuid. Hard delete требует FRACTAL_ALLOW_HARD_DELETE=1.",
        input_schema={
            "type": "object",
            "properties": {
                "uuid": {"type": "string", "maxLength": 512},
                "hard": {"type": "boolean", "default": False},
            },
            "required": ["uuid"],
        },
    ),
]

_framing_mode: str | None = None
_should_exit = False
_graphiti = None

# Boundary bounds: an MCP client is an AI agent, i.e. untrusted input with a
# valid schema in front of it. Everything below is validated BEFORE the
# graph is touched, so a malformed call fails fast and writes nothing.
MAX_FRAME_BYTES = 8 * 1024 * 1024
MAX_HEADER_LINE_BYTES = 8192
MAX_HEADER_LINES = 32
MAX_QUERY_CHARS = 10_000
MAX_TEXT_CHARS = 1_000_000
MAX_LABEL_CHARS = 512
MAX_SOURCE_DESCRIPTION_CHARS = 200
MAX_TOOL_NAMES = 500
_MEMORY_TYPES = {"personal", "project", "knowledge", "experience"}
# A hung graph/provider must not hang the server (and every later call
# queued behind it) forever. Writes get longer: extraction is LLM-bound.
_TOOL_TIMEOUT_SECONDS = {
    "memory.search_knowledge": 60.0,
    "memory.search_experience": 60.0,
    "memory.delete": 60.0,
    "memory.remember": 600.0,
    "memory.upload": 600.0,
}


class _BadRequest(ValueError):
    """A client error whose message is safe to return verbatim."""


def _write(msg: dict[str, Any]) -> None:
    mode = _framing_mode or "lsp"
    # A lone surrogate from stored data must not kill the server on encode.
    body = json.dumps(msg, ensure_ascii=False).encode("utf-8", errors="replace")
    if mode == "ndjson":
        sys.stdout.buffer.write(body + b"\n")
    else:
        sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("ascii"))
        sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()


def _readline_bounded(limit: int) -> bytes | None:
    """One line, or None on EOF / an overlong line (stream cannot resync)."""
    line = sys.stdin.buffer.readline(limit + 2)
    if not line:
        return None
    if len(line) > limit and not line.endswith(b"\n"):
        return None
    return line


def _read_message() -> Any | None:
    global _framing_mode

    while True:
        first = _readline_bounded(MAX_FRAME_BYTES)
        if first is None:
            return None
        if not first.strip():
            continue

        stripped = first.strip()
        lower = stripped.lower()
        is_header = lower.startswith(b"content-length:") or (
            b":" in stripped and not stripped.startswith((b"{", b"["))
        )

        if is_header:
            headers: dict[str, str] = {}

            def consume(raw: bytes) -> bool:
                text = raw.decode("ascii", errors="ignore").strip()
                if ":" in text:
                    key, value = text.split(":", 1)
                    key, value = key.strip().lower(), value.strip()
                    if key in headers and headers[key] != value:
                        return False  # conflicting duplicate: framing is ambiguous
                    headers[key] = value
                return True

            if not consume(first):
                return None
            for _ in range(MAX_HEADER_LINES):
                line = _readline_bounded(MAX_HEADER_LINE_BYTES)
                if line is None:
                    return None
                if not line.strip():
                    break
                if not consume(line):
                    return None
            else:
                return None  # header block never terminated

            raw_length = headers.get("content-length", "")
            if not raw_length.isdigit():
                # Without a trustworthy length the body boundary is unknown;
                # continuing would parse body bytes as the next message.
                return None
            length = int(raw_length)
            if length <= 0 or length > MAX_FRAME_BYTES:
                return None

            raw = sys.stdin.buffer.read(length)
            if len(raw) < length:
                return None
            _framing_mode = "lsp"
            try:
                return json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                continue  # frame was consumed whole; the stream is in sync

        _framing_mode = _framing_mode or "ndjson"
        try:
            return json.loads(stripped.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            continue


async def _get_graphiti():
    global _graphiti
    if _graphiti is None:
        _graphiti = await get_graphiti_client().ensure_ready()
    return _graphiti


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    """Schema-integer or refusal. Coercing used to accept True as 1, "10" as
    10, 10.9 as 10 and crash with OverflowError on inf."""
    if value is None:
        return default
    if isinstance(value, bool):
        raise _BadRequest("limit must be an integer")
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise _BadRequest("limit must be an integer")
        value = int(value)
    if not isinstance(value, int):
        raise _BadRequest("limit must be an integer")
    return max(minimum, min(maximum, value))


def _clean_str(value: Any, field: str, *, max_chars: int, single_line: bool = False) -> str:
    if not isinstance(value, str):
        raise _BadRequest(f"{field} must be a string")
    cleaned = value.strip()
    if not cleaned:
        raise _BadRequest(f"{field} is required")
    if len(cleaned) > max_chars:
        raise _BadRequest(f"{field} exceeds {max_chars} characters")
    # Surrogates crash UTF-8 encoding downstream in every field; in
    # single-line identifiers bidi/zero-width format chars additionally
    # forge look-alike uuids/group ids/tool names.
    if any(unicodedata.category(ch) == "Cs" for ch in cleaned):
        raise _BadRequest(f"{field} must not contain surrogate characters")
    if single_line and any(
            unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp"}
            for ch in cleaned):
        raise _BadRequest(f"{field} must be a single line without control characters")
    return cleaned


def _optional_str(args: dict[str, Any], field: str, *, max_chars: int = MAX_LABEL_CHARS) -> str | None:
    value = args.get(field)
    if value is None:
        return None
    return _clean_str(value, field, max_chars=max_chars, single_line=True)


def _source_description(args: dict[str, Any], default: str) -> str:
    value = args.get("source_description")
    if value is None or value == "":
        return default
    return _clean_str(value, "source_description",
                      max_chars=MAX_SOURCE_DESCRIPTION_CHARS, single_line=True)


def _tool_names(args: dict[str, Any], field: str) -> list[str] | None:
    value = args.get(field)
    if value is None:
        return None
    # A bare string is not a tool set; downstream it would read as one name
    # here and per-character elsewhere. The schema says array: enforce it.
    if not isinstance(value, (list, tuple)) or len(value) > MAX_TOOL_NAMES:
        raise _BadRequest(f"{field} must be an array of at most {MAX_TOOL_NAMES} strings")
    return [_clean_str(item, field, max_chars=MAX_LABEL_CHARS, single_line=True) for item in value]


def _memory_type(args: dict[str, Any], *, default: str | None) -> str | None:
    value = args.get("memory_type", default)
    if value is None:
        if default is not None:
            return default
        return None
    if not isinstance(value, str) or value not in _MEMORY_TYPES:
        raise _BadRequest("invalid memory_type")
    return value


def _validate_derivation_shape(args: dict[str, Any]) -> None:
    """Exact enum, checked before the graph is touched: "Retelling" or
    "retelling " used to slip past the receipt requirement entirely."""
    derivation = args.get("derivation")
    if derivation is not None and derivation != "retelling":
        raise _BadRequest('derivation must be "retelling" or null')
    derived = args.get("derived_from")
    if derived is not None and not isinstance(derived, dict):
        raise ReadReceiptRejected("bad_request", "derived_from must be an object")


def _tool_timeout(name: str) -> float:
    override = os.getenv("FRACTAL_MCP_TOOL_TIMEOUT_SECONDS")
    if override:
        try:
            parsed = float(override)
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed) and 0 < parsed <= 3600:
            return parsed
    return _TOOL_TIMEOUT_SECONDS.get(name, 60.0)


async def _verified_derivation(graphiti, owner: str, args: dict[str, Any]) -> VerifiedReceipt | None:
    """The read receipt a write is derived from, verified now; None only for a plain (legacy) write.

    A text declared as a retelling (``derivation``) or carrying ``derived_from`` must have a receipt that verifies,
    otherwise the write is refused before Graphiti is called. Old clients send neither and keep the previous
    behaviour (origin agent_derived, no link to what they read) unless the owner sets
    FRACTAL_MCP_REQUIRE_READ_RECEIPT=1, which refuses every agent write without a verifiable receipt."""
    _validate_derivation_shape(args)
    derived = args.get("derived_from")
    if derived is None:
        if args.get("derivation") == "retelling":
            raise ReadReceiptRejected("receipt_required", "a text declared as a retelling needs derived_from")
        if os.getenv("FRACTAL_MCP_REQUIRE_READ_RECEIPT") == "1":
            raise ReadReceiptRejected("receipt_required", "this server requires derived_from for agent writes")
        return None
    return await verify_read_receipt(graphiti, user_id=owner, receipt_id=derived.get("receipt_id"),
                                     source_ids=derived.get("source_ids"))


async def _tool_call(name: str, args: dict[str, Any]) -> Any:
    # Every argument is validated before _get_graphiti(): a malformed call
    # must fail fast, never reach the graph, and never be coerced into a
    # different call than the client sent (hard="false" used to mean True;
    # text=123 used to be stored as "123").
    if not isinstance(args, dict):
        raise _BadRequest("arguments must be an object")
    owner = get_instance_user_id()

    if name == "memory.search_knowledge":
        query = _clean_str(args.get("query"), "query", max_chars=MAX_QUERY_CHARS)
        limit = _bounded_int(args.get("limit"), default=10, minimum=1, maximum=50)
        group_id = _optional_str(args, "group_id")
        graphiti = await _get_graphiti()
        found = await search_knowledge_with_receipt(
            graphiti, query, user_id=owner, limit=limit, group_id=group_id,
        )
        # "read_receipt": the server's record of exactly what was delivered; pass its receipt_id and the source uuids
        # you used as derived_from to memory.remember / memory.upload (null when nothing was delivered).
        return found

    if name == "memory.search_experience":
        mode = args.get("mode")
        if mode is None:
            mode = "success"
        # ""/0/False used to coerce to success; a list crashed unhashable.
        if not isinstance(mode, str) or mode not in {"success", "antipatterns"}:
            raise _BadRequest("mode must be success or antipatterns")
        kwargs = {
            "task_type": _optional_str(args, "task_type"),
            "context_hash": _optional_str(args, "context_hash"),
            "limit": _bounded_int(args.get("limit"), default=5, minimum=1, maximum=50),
        }
        available_tools = _tool_names(args, "available_tools")
        forbidden_tools = _tool_names(args, "forbidden_tools")
        if mode == "antipatterns" and (
            available_tools is not None or forbidden_tools is not None
        ):
            # Antipattern grouping cannot honour tool constraints;
            # silently dropping them would fake a constrained answer.
            raise _BadRequest(
                "available_tools/forbidden_tools apply only to mode=success"
            )
        graphiti = await _get_graphiti()
        if mode == "success":
            items = await get_success_patterns(
                graphiti, **kwargs,
                available_tools=available_tools, forbidden_tools=forbidden_tools,
            )
        else:
            items = await get_antipatterns(graphiti, **kwargs)
        return {"mode": mode, "items": items}

    if name in {"memory.remember", "memory.upload"}:
        text = _clean_str(args.get("text"), "text", max_chars=MAX_TEXT_CHARS)
        _validate_derivation_shape(args)
        source_description = _source_description(
            args, "mcp_remember" if name == "memory.remember" else "mcp_upload")
        if name == "memory.remember":
            memory_type = _memory_type(args, default=None)
            graphiti = await _get_graphiti()
            receipt = await _verified_derivation(graphiti, owner, args)  # before anything reaches Graphiti
            return await MemoryOps(graphiti, owner).remember_text(
                text, memory_type=memory_type, source_description=source_description,
                origin_class="agent_derived", read_receipt=receipt,
            )
        memory_type = _memory_type(args, default="knowledge")
        graphiti = await _get_graphiti()
        receipt = await _verified_derivation(graphiti, owner, args)
        return await ingest_text_document(
            graphiti, text, source_description=source_description, user_id=owner,
            group_id=resolve_group_id(memory_type), origin_class="agent_derived",
            read_receipt=receipt,
        )

    if name == "memory.delete":
        uuid = _clean_str(args.get("uuid"), "uuid", max_chars=MAX_LABEL_CHARS, single_line=True)
        if any(ch.isspace() for ch in uuid):
            raise _BadRequest("uuid must not contain whitespace")
        hard = args.get("hard", False)
        if not isinstance(hard, bool):
            raise _BadRequest("hard must be a boolean")
        if hard and os.getenv("FRACTAL_ALLOW_HARD_DELETE") != "1":
            raise PermissionError("hard delete is disabled; set FRACTAL_ALLOW_HARD_DELETE=1 explicitly")
        graphiti = await _get_graphiti()
        result = await erase_node(graphiti, uuid=uuid, hard=hard)
        if result["deleted"]:
            clear_user_buffer(owner)
            clear_recent_memories(owner)
        return result

    raise _BadRequest("Unknown tool")  # never echo an unbounded client name


def _tools_list_payload() -> list[dict[str, Any]]:
    return [
        {"name": tool.name, "description": tool.description, "inputSchema": tool.input_schema}
        for tool in TOOLS
    ]


def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


async def handle(msg: Any) -> dict[str, Any] | None:
    global _should_exit

    # A non-object message (list/str/int from a confused client) used to
    # crash handle() and take the whole server down with it.
    if not isinstance(msg, dict):
        return _error(None, -32600, "Invalid Request")
    req_id = msg.get("id")
    if req_id is not None and (isinstance(req_id, bool) or not isinstance(req_id, (str, int))):
        return _error(None, -32600, "Invalid Request: id must be a string, integer or null")
    if isinstance(req_id, str) and (len(req_id) > 128 or any(
            unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
            for ch in req_id)):
        # The id is echoed in every response: no unbounded/bidi echo.
        return _error(None, -32600, "Invalid Request: id is too long or dirty")
    method = msg.get("method")
    if not isinstance(method, str) or not method:
        return _error(req_id, -32600, "Invalid Request") if req_id is not None else None
    params = msg.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _error(req_id, -32602, "Invalid params") if req_id is not None else None

    if method == "initialize":
        protocol_version = params.get("protocolVersion")
        if (not isinstance(protocol_version, str) or not protocol_version.strip()
                or len(protocol_version) > 64
                or any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                       for ch in protocol_version)):
            protocol_version = "2024-11-05"
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": protocol_version,
                "serverInfo": {"name": "fractal-memory-mcp", "version": "0.3.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method in {"initialized", "notifications/initialized"}:
        return None
    if method == "shutdown":
        return {"jsonrpc": "2.0", "id": req_id, "result": None}
    if method == "exit":
        _should_exit = True
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tools_list_payload()}}
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(name, str) or not isinstance(arguments, dict) \
                or len(name) > 128 or any(
                    unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                    for ch in name):
            return _error(req_id, -32602, "Invalid params: name and arguments are required")
        try:
            output = await asyncio.wait_for(
                _tool_call(name, arguments), timeout=_tool_timeout(name))
            text = json.dumps(output, ensure_ascii=False, indent=2) if not isinstance(output, str) else output
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text}]},
            }
        except asyncio.TimeoutError:
            # Cancellation stops our wait, not necessarily the graph write;
            # say so instead of claiming nothing happened.
            return _error(req_id, -32000,
                          f"tool {name} timed out; the operation may still complete server-side")
        except (_BadRequest, ReadReceiptRejected, PermissionError) as exc:
            return _error(req_id, -32000, str(exc))
        except Exception as exc:  # noqa: BLE001
            # Internal errors can embed connection URIs/credentials; the
            # client gets the type, the detail stays server-side.
            print(f"mcp tool failed: {type(exc).__name__}", file=sys.stderr)
            return _error(req_id, -32000, f"internal error ({type(exc).__name__})")
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}
    if req_id is not None:
        return _error(req_id, -32601, "Method not found")
    return None


def run() -> None:
    async def amain():
        loop = asyncio.get_running_loop()
        while True:
            msg = await loop.run_in_executor(None, _read_message)
            if msg is None:
                break
            try:
                response = await handle(msg)
            except Exception as exc:  # noqa: BLE001 - one bad message must not kill the server
                print(f"mcp handle failed: {type(exc).__name__}", file=sys.stderr)
                response = _error(None, -32603, "Internal error")
            if response is not None:
                try:
                    _write(response)
                except (BrokenPipeError, OSError):
                    break
            if _should_exit:
                break

    asyncio.run(amain())


if __name__ == "__main__":
    run()
