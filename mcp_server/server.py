from __future__ import annotations

import asyncio
import datetime
import decimal
import json
import math
import os
import sys
import unicodedata
import uuid as _uuid
from dataclasses import dataclass
from typing import Any

from core import get_graphiti_client
from core.driver_bounds import bounded_await
from core.instance import get_instance_user_id
from core.memory_ops import MemoryOps, clear_recent_memories
from core.conversation_buffer import clear_user_buffer
from core.erasure_guard import erase_node
from experience.retrieval import get_antipatterns, get_success_patterns
from knowledge.ingest import ingest_text_document, resolve_group_id
from core.read_receipts import ReadReceiptRejected, VerifiedReceipt, verify_read_receipt
from core.text_utils import safe_stderr_print, safe_type_name, strict_json_float
from knowledge.retrieval import search_knowledge_with_receipt


def _real_isinstance(value: Any, types: Any) -> bool:
    """Real-type classification: never consults a hostile ``__class__``.

    Raw isinstance() reads the ``__class__`` attribute, so an in-process
    object whose ``__class__`` property raises KeyboardInterrupt/SystemExit
    (or carries a secret) escaped verbatim through every validation gate
    below, and a ``__class__=str/dict/bool`` spoof was attested as the
    genuine type and then crashed base-class reads (probed 2026-12-17:
    HOLES=49/55). Honest subclasses still pass; reads go through the
    base class so subclass method overrides attest nothing either.
    """
    return issubclass(type(value), types)


def _exact_str(value: str) -> str:
    """The exact-str copy of a real str (subclass overrides dropped)."""
    return value if type(value) is str else str.__getitem__(value, slice(None))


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
            "additionalProperties": False,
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
            "additionalProperties": False,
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
            "additionalProperties": False,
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
                    "additionalProperties": False,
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
            "additionalProperties": False,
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
                    "additionalProperties": False,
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
            "additionalProperties": False,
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
# Lifecycle state: tools/call is fail-closed until initialize, and
# again after shutdown (a fresh initialize starts a new session).
# Before this, a call before initialize / after shutdown / sent as a
# notification (no id) executed anyway (probed 2026-12-16).
_initialized = False
_shutdown = False
_graphiti = None
# The wrapper that produced _graphiti. _graphiti alone is only a mirror:
# a raw Graphiti cached forever bypassed get_graphiti_client()'s identity
# refusal, so after NEO4J_*/OPENAI_*/GRAPHITI_* rotation, reset/force_new
# or close, MCP kept reading/writing through the previous database and
# credential (probed 2026-12-16). None with _graphiti set means an
# explicitly injected instance (integration tests), never production.
_graphiti_client = None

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


_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc-class viramas/stems render as nothing after a base letter, so
# "uuid"+U+A9C0 minted an invisible twin identity past the blank/category
# checks; the other (visible) Mc vowel signs stay legitimate.
from core.text_utils import MC_VIRAMA_GLYPHS

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _invisible(ch: str) -> bool:
    return (ch in _BLANK_GLYPHS or ch in _FORMAT_MN
            or unicodedata.category(ch) in {"Cn", "Co"})


def _is_variation_selector(ch: str) -> bool:
    return "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"


def _dirty_label(value: str) -> bool:
    """Echoed/identity label carrying invisible twins or an unstable spelling."""
    if unicodedata.normalize("NFKC", value) != value:
        return True
    for index, ch in enumerate(value):
        category = unicodedata.category(ch)
        if (_invisible(ch) or ch in _MC_VIRAMAS
                or category in {"Cc", "Cf", "Cs", "Me", "Zl", "Zp"}
                or (category == "Zs" and ch != " ")):
            return True
        # A variation selector after a letter/digit changes nothing the
        # reader sees ("abc"+VS16 twin); after a symbol it is honest
        # emoji presentation ("☀️") and stays legal.
        if (_is_variation_selector(ch) and index
                and unicodedata.category(value[index - 1])[0] in "LN"):
            return True
    return False


def _has_visible_base(value: str) -> bool:
    """A base a reader can inspect: letter, number or pictograph (So).
    Punctuation/symbol-only "..." / "$" attested a phantom query, text or
    identity; blank glyphs are excluded despite their Lo/So categories."""
    return any(ch not in _BLANK_GLYPHS
               and (unicodedata.category(ch)[0] in "LN"
                    or unicodedata.category(ch) == "So")
               for ch in value)


def _loads(raw: bytes) -> Any:
    """Strict JSON: duplicate keys last-wins would let one frame carry two
    different calls ({"hard":false,"hard":true}); NaN/Infinity are not JSON."""
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate key")
            obj[key] = value
        return obj
    def constant(name):
        raise ValueError("non-JSON constant")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs,
                      parse_constant=constant, parse_float=strict_json_float)


class _BadRequest(ValueError):
    """A client error whose message is safe to return verbatim."""


class _PermissionDenied(PermissionError):
    """An intended refusal whose static message is safe to return verbatim.

    A bare PermissionError from deeper code (filesystem, driver, tool) can
    carry paths or credentials in its message, so only this exact typed
    refusal is echoed to the client; anything else is type-only.
    """


def _json_safe(value: Any, _depth: int = 0, _seen: frozenset = frozenset()) -> Any:
    """A JSON-serialisable copy of a tool result, whatever the store returned.

    ``json.dumps`` without ``allow_nan=False`` emitted bare ``NaN`` /
    ``Infinity`` — invalid JSON a strict client rejects. And a result
    containing a ``datetime`` raised TypeError *after* a successful write,
    surfacing as an internal error: the client retries and duplicates the
    write. Sanitising first means the answer describes the operation that
    actually happened. Non-finite floats become their string spelling
    (visible, valid), datetimes/UUIDs/Decimals their text form, cycles and
    absurd nesting explicit markers instead of a crash.
    """
    if value is None or _real_isinstance(value, bool):
        return value
    if _real_isinstance(value, int):
        # Beyond the int-to-string digit limit dumps() raises; keep the
        # exact value as text instead of losing the whole response.
        # Past ~4300 digits str() itself raises (probed 2026-12-17:
        # 10**5000 as value and as dict key), so name the size instead.
        exact = int.__int__(value)
        if abs(exact) < 10**18:
            return exact
        if exact.bit_length() <= 14_200:  # ~4275 digits, under the limit
            return str(exact)
        return f"<int: {exact.bit_length()} bits>"
    if _real_isinstance(value, float):
        exact_f = float.__float__(value)
        return exact_f if math.isfinite(exact_f) else str(exact_f)
    if _real_isinstance(value, str):
        return str.__getitem__(value, slice(None)) if type(value) is not str else value
    # A hostile tzinfo/buffer/__str__ raising a BaseException subclass
    # (KeyboardInterrupt/SystemExit/custom, secret in the message)
    # escaped verbatim (probed 2026-12-17, HOLES=10/11): serialisation
    # runs after the operation already happened, so it must degrade to
    # an explicit marker, never kill the server or mask the success
    # into a retryable internal error. Sync code, no await point, so
    # no genuine cancellation is swallowed.
    for _cls in (datetime.datetime, datetime.date, datetime.time):
        if _real_isinstance(value, _cls):
            try:
                return _cls.isoformat(value)
            except BaseException:  # noqa: BLE001 - hostile tzinfo
                return f"<unserialisable {safe_type_name(value)}>"
    for _cls in (_uuid.UUID, decimal.Decimal):
        if _real_isinstance(value, _cls):
            try:
                return _cls.__str__(value)
            except BaseException:  # noqa: BLE001
                return f"<unserialisable {safe_type_name(value)}>"
    if _real_isinstance(value, (bytes, bytearray)):
        try:
            return memoryview(value).tobytes().decode(
                "utf-8", errors="replace")
        except BaseException:  # noqa: BLE001 - hostile __buffer__
            return f"<unserialisable {safe_type_name(value)}>"
    if _depth > 50:
        return "<nested too deeply>"
    if id(value) in _seen:
        return "<cycle>"
    seen = _seen | {id(value)}
    if _real_isinstance(value, dict):
        return {
            _json_safe_key(key): _json_safe(item, _depth + 1, seen)
            for key, item in dict.items(value)
        }
    for _cls in (list, tuple, set, frozenset):
        if _real_isinstance(value, _cls):
            return [_json_safe(item, _depth + 1, seen)
                    for item in _cls.__iter__(value)]
    try:
        return str(value)
    except BaseException:  # noqa: BLE001 - hostile __str__ must not mask success
        return f"<unserialisable {safe_type_name(value)}>"


def _json_safe_key(key: Any) -> str:
    """A JSON object key that cannot raise: str(key) on a hostile key
    escaped verbatim with its secret, and a >4300-digit int key raised
    ValueError, both after the operation had already succeeded
    (probed 2026-12-17). Honest str/int/float/bool/None keys keep
    their previous spelling; anything else degrades to a marker."""
    if _real_isinstance(key, str):
        return _exact_str(key)
    if type(key) is bool:
        return "True" if key else "False"
    if key is None:
        return "None"
    if _real_isinstance(key, int):
        exact = int.__int__(key)
        if exact.bit_length() <= 14_200:
            return str(exact)
        return f"<int: {exact.bit_length()} bits>"
    if _real_isinstance(key, float):
        return str(float.__float__(key))
    try:
        return str(key)
    except BaseException:  # noqa: BLE001 - hostile __str__, sync, no await
        return f"<unserialisable {safe_type_name(key)}>"


def _dumps_safe(value: Any, **kwargs) -> str:
    """Strict-JSON dumps of a sanitised value; never raises on result shape.

    No ``default=str``: _json_safe already returns only exact JSON
    shapes, so the encoder must never call user code. A default would
    let a hostile ``__str__`` escape after the operation succeeded.
    """
    return json.dumps(
        _json_safe(value), ensure_ascii=False, allow_nan=False, **kwargs,
    )


def _write_safe_msg(msg: Any) -> Any:
    """The response envelope as exact JSON shapes, id preserved exactly.

    _json_safe stringifies ints >= 10**18 (exact text for tool-result
    payloads), but a JSON-RPC id must round-trip as the same number or
    the client cannot correlate the response. Preserve a real int id
    within the int-to-string digit limit; everything else goes through
    _json_safe, whose base-class container reads mean a list/tuple
    subclass iterator cannot forge the attested contents (probed
    2026-12-17: raw json.dumps emitted the forged items, and
    default=str let hostile __str__/tzinfo/container overrides escape
    verbatim with their secret, HOLES=7/12).
    """
    if not _real_isinstance(msg, dict):
        return _json_safe(msg)
    safe: dict[str, Any] = {}
    for key, value in dict.items(msg):
        safe_key = _json_safe_key(key)
        if safe_key == "id" and _real_isinstance(value, int) \
                and type(value) is not bool:
            exact = int.__int__(value)
            safe[safe_key] = exact if exact.bit_length() <= 14_200 \
                else f"<int: {exact.bit_length()} bits>"
        else:
            safe[safe_key] = _json_safe(value)
    return safe


def _write(msg: dict[str, Any]) -> None:
    mode = _framing_mode or "lsp"
    # A lone surrogate from stored data must not kill the server on encode,
    # and NaN/Infinity must never leave as invalid JSON. Sanitise first:
    # serialisation runs after the operation already happened, so it
    # must describe that operation, never kill the server or mask the
    # success into a retryable error that duplicates a write.
    body = json.dumps(
        _write_safe_msg(msg), ensure_ascii=False, allow_nan=False,
    ).encode("utf-8", errors="replace")
    if mode == "ndjson":
        payload = body + b"\n"
    else:
        payload = (f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
                   + body)
    # write() may accept only part of the frame (non-blocking/full
    # pipe): ignoring its return attested a truncated frame as sent
    # and the next frame desynchronised the stream (probed
    # 2026-12-17: 3 of 102 bytes, no error, both framings). Loop
    # until the whole payload is out; a zero/None/invalid return is
    # an OSError so run() stops instead of continuing desynced.
    buffer = sys.stdout.buffer
    view = memoryview(payload)
    while view:
        written = buffer.write(view)
        if type(written) is not int or written <= 0 \
                or written > len(view):
            raise OSError("mcp stdout short write")
        view = view[written:]
    buffer.flush()


def _readline_bounded(limit: int) -> bytes | None:
    """One line, or None on EOF / an overlong line (stream cannot resync).

    The cap is on content, not content-plus-terminator: a limit+1 line
    whose newline still fitted the read window used to pass (probed
    2026-12-17). A non-bytes return (str/hostile subclass) is a broken
    stream, not a frame to attest or crash on.
    """
    try:
        line = sys.stdin.buffer.readline(limit + 2)
    except OSError:
        return None
    if _real_isinstance(line, (bytearray, memoryview)):
        line = memoryview(line).tobytes()
    if type(line) is not bytes or not line:
        return None
    content = line[:-1] if line.endswith(b"\n") else line
    if content.endswith(b"\r"):
        content = content[:-1]
    if len(content) > limit:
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
                # errors="ignore" silently dropped non-ASCII bytes, so
                # "Content-Len\xffgth: 1\xff2" was attested as length 12
                # (probed 2026-12-17). Headers are printable ASCII + tab;
                # anything else makes the framing ambiguous: close.
                body = raw.rstrip(b"\r\n")
                # The first line was read under the frame cap, so the
                # header cap must be re-checked here for every line.
                if len(body) > MAX_HEADER_LINE_BYTES:
                    return False
                if any(b != 9 and not 32 <= b <= 126 for b in body):
                    return False
                text = body.decode("ascii").strip()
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
            if not raw_length.isdigit() or len(raw_length) > 18:
                # Without a trustworthy length the body boundary is unknown;
                # continuing would parse body bytes as the next message.
                # The digit cap also keeps int() below Python's conversion
                # limit: 5000 digits inside the header cap used to crash
                # the reader with ValueError instead of closing (2026-12-17).
                return None
            length = int(raw_length)
            if length <= 0 or length > MAX_FRAME_BYTES:
                return None

            # read() may return short chunks (raw/non-blocking stream):
            # one call dropped a complete frame as if EOF (probed
            # 2026-12-17, mirror of the partial-write hole). Loop to the
            # declared length; EOF, a non-bytes chunk, or an overshoot
            # past the frame boundary closes instead of desyncing.
            chunks: list[bytes] = []
            remaining = length
            while remaining:
                try:
                    chunk = sys.stdin.buffer.read(remaining)
                except OSError:
                    return None
                if _real_isinstance(chunk, (bytearray, memoryview)):
                    chunk = memoryview(chunk).tobytes()
                if type(chunk) is not bytes or not chunk \
                        or len(chunk) > remaining:
                    return None
                chunks.append(chunk)
                remaining -= len(chunk)
            raw = b"".join(chunks)
            _framing_mode = "lsp"
            try:
                return _loads(raw)
            except (ValueError, UnicodeDecodeError, RecursionError):
                continue  # frame was consumed whole; the stream is in sync

        _framing_mode = _framing_mode or "ndjson"
        try:
            return _loads(stripped)
        except (ValueError, UnicodeDecodeError, RecursionError):
            continue


async def _get_graphiti():
    global _graphiti, _graphiti_client
    if _graphiti is not None and _graphiti_client is None:
        # Explicitly injected instance (integration tests set _graphiti
        # directly); production below always records its wrapper, so a
        # production cache can never take this branch.
        return _graphiti
    # Re-ask on every call, like app.py/main.py: get_graphiti_client()
    # refuses a rotated NEO4J_*/OPENAI_*/GRAPHITI_* identity and returns
    # the replacement wrapper after reset/force_new, and ensure_ready()
    # is a fast path once ready but re-initializes after close and
    # never attests a failed init. Returning the mirror without asking
    # silently kept the previous database/credential alive. On refusal
    # or failed init the mirror is left untouched but never returned;
    # rotating back / recovering re-attests through the same checks.
    client = get_graphiti_client()
    graphiti = await client.ensure_ready()
    _graphiti, _graphiti_client = graphiti, client
    return graphiti


def _bounded_int(value: Any, *, default: int, minimum: int, maximum: int) -> int:
    """Schema-integer or refusal. Coercing used to accept True as 1, "10" as
    10, 10.9 as 10 and crash with OverflowError on inf."""
    if value is None:
        return default
    if _real_isinstance(value, bool):
        raise _BadRequest("limit must be an integer")
    if _real_isinstance(value, float):
        exact_f = float.__float__(value)
        if not math.isfinite(exact_f) or not exact_f.is_integer():
            raise _BadRequest("limit must be an integer")
        value = int(exact_f)
    if not _real_isinstance(value, int):
        raise _BadRequest("limit must be an integer")
    return max(minimum, min(maximum, int.__int__(value)))


def _clean_str(value: Any, field: str, *, max_chars: int, single_line: bool = False) -> str:
    if not _real_isinstance(value, str):
        raise _BadRequest(f"{field} must be a string")
    cleaned = _exact_str(value).strip()
    if not cleaned:
        raise _BadRequest(f"{field} is required")
    if len(cleaned) > max_chars:
        raise _BadRequest(f"{field} exceeds {max_chars} characters")
    # Surrogates crash UTF-8 encoding downstream in every field; in
    # single-line identifiers bidi/zero-width format chars additionally
    # forge look-alike uuids/group ids/tool names.
    if any(unicodedata.category(ch) == "Cs" for ch in cleaned):
        raise _BadRequest(f"{field} must not contain surrogate characters")
    if single_line and _dirty_label(cleaned):
        # Braille-blank/private-use/noncharacter suffixes and NFD/NBSP
        # spellings minted invisible twins of uuids/group ids/tool names.
        raise _BadRequest(f"{field} must be a single line without control characters")
    if not _has_visible_base(cleaned):
        # Invisible- or punctuation-only query/text/identity attested a
        # search, write or deletion of nothing a reader can inspect.
        raise _BadRequest(f"{field} is required")
    return cleaned


def _optional_str(args: dict[str, Any], field: str, *, max_chars: int = MAX_LABEL_CHARS) -> str | None:
    value = dict.get(args, field)
    if value is None:
        return None
    return _clean_str(value, field, max_chars=max_chars, single_line=True)


def _source_description(args: dict[str, Any], default: str) -> str:
    value = dict.get(args, "source_description")
    if value is None or (_real_isinstance(value, str) and _exact_str(value) == ""):
        return default
    return _clean_str(value, "source_description",
                      max_chars=MAX_SOURCE_DESCRIPTION_CHARS, single_line=True)


def _tool_names(args: dict[str, Any], field: str) -> list[str] | None:
    value = dict.get(args, field)
    if value is None:
        return None
    # A bare string is not a tool set; downstream it would read as one name
    # here and per-character elsewhere. The schema says array: enforce it.
    if not _real_isinstance(value, (list, tuple)):
        raise _BadRequest(f"{field} must be an array of at most {MAX_TOOL_NAMES} strings")
    _cls = list if _real_isinstance(value, list) else tuple
    if _cls.__len__(value) > MAX_TOOL_NAMES:
        raise _BadRequest(f"{field} must be an array of at most {MAX_TOOL_NAMES} strings")
    return [_clean_str(item, field, max_chars=MAX_LABEL_CHARS, single_line=True)
            for item in _cls.__iter__(value)]


def _memory_type(args: dict[str, Any], *, default: str | None) -> str | None:
    value = dict.get(args, "memory_type", default)
    if value is None:
        if default is not None:
            return default
        return None
    if not _real_isinstance(value, str) or _exact_str(value) not in _MEMORY_TYPES:
        raise _BadRequest("invalid memory_type")
    return _exact_str(value)


def _reject_unknown_arguments(name: str, args: dict[str, Any]) -> None:
    """Refuse arguments the tool schema does not declare.

    Unknown keys used to be silently ignored: ``memory.delete`` with
    ``{"uuid": ..., "user_id": "victim", "confirm": true}`` executed in
    owner scope as if the client had asked for exactly that. A client
    sending undeclared arguments believes they mean something (another
    scope, a confirmation gate); silently dropping them runs a different
    call than the client sent. Schemas declare additionalProperties:
    false, and this enforces it server-side for clients that do not.
    """
    if not _real_isinstance(name, str):
        raise _BadRequest("Unknown tool")
    name = _exact_str(name)
    tool = next((t for t in TOOLS if t.name == name), None)
    if tool is None:
        raise _BadRequest("Unknown tool")  # never echo an unbounded client name
    allowed = set(tool.input_schema.get("properties", {}))
    # Only an exact-str key can be allowed; a non-str key is unknown by
    # definition, decided without invoking its hostile __hash__/__eq__.
    unknown = [key for key in dict.keys(args)
               if not (_real_isinstance(key, str) and _exact_str(key) in allowed)]
    if unknown:
        shown = ", ".join(
            _exact_str(key) for key in unknown
            if _real_isinstance(key, str) and len(_exact_str(key)) <= 64
            and not _dirty_label(_exact_str(key))
        )
        raise _BadRequest(
            f"unknown arguments for {name}" + (f": {shown}" if shown else "")
        )


def _validate_derivation_shape(args: dict[str, Any]) -> None:
    """Exact enum, checked before the graph is touched: "Retelling" or
    "retelling " used to slip past the receipt requirement entirely."""
    derivation = dict.get(args, "derivation")
    if derivation is not None and not (
            _real_isinstance(derivation, str)
            and _exact_str(derivation) == "retelling"):
        raise _BadRequest('derivation must be "retelling" or null')
    derived = dict.get(args, "derived_from")
    if derived is not None and not _real_isinstance(derived, dict):
        raise ReadReceiptRejected("bad_request", "derived_from must be an object")
    if _real_isinstance(derived, dict):
        # Nested additionalProperties: false, same rule as top-level args.
        unknown = [key for key in dict.keys(derived)
                   if not (_real_isinstance(key, str)
                           and _exact_str(key) in {"receipt_id", "source_ids"})]
        if unknown:
            raise ReadReceiptRejected(
                "bad_request", "derived_from has unknown fields")


def _tool_timeout(name: str) -> float:
    if type(name) is not str:
        name = ""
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
    derived = dict.get(args, "derived_from")
    if derived is None:
        _derivation = dict.get(args, "derivation")
        if _real_isinstance(_derivation, str) \
                and _exact_str(_derivation) == "retelling":
            raise ReadReceiptRejected("receipt_required", "a text declared as a retelling needs derived_from")
        if os.getenv("FRACTAL_MCP_REQUIRE_READ_RECEIPT") == "1":
            raise ReadReceiptRejected("receipt_required", "this server requires derived_from for agent writes")
        return None
    return await verify_read_receipt(graphiti, user_id=owner, receipt_id=dict.get(derived, "receipt_id"),
                                     source_ids=dict.get(derived, "source_ids"))


async def _tool_call(name: str, args: dict[str, Any]) -> Any:
    # Every argument is validated before _get_graphiti(): a malformed call
    # must fail fast, never reach the graph, and never be coerced into a
    # different call than the client sent (hard="false" used to mean True;
    # text=123 used to be stored as "123").
    if not _real_isinstance(args, dict):
        raise _BadRequest("arguments must be an object")
    if _real_isinstance(name, str):
        name = _exact_str(name)
    _reject_unknown_arguments(name, args)
    owner = get_instance_user_id()

    if name == "memory.search_knowledge":
        query = _clean_str(dict.get(args, "query"), "query", max_chars=MAX_QUERY_CHARS)
        limit = _bounded_int(dict.get(args, "limit"), default=10, minimum=1, maximum=50)
        group_id = _optional_str(args, "group_id")
        graphiti = await _get_graphiti()
        found = await search_knowledge_with_receipt(
            graphiti, query, user_id=owner, limit=limit, group_id=group_id,
        )
        # "read_receipt": the server's record of exactly what was delivered; pass its receipt_id and the source uuids
        # you used as derived_from to memory.remember / memory.upload (null when nothing was delivered).
        return found

    if name == "memory.search_experience":
        mode = dict.get(args, "mode")
        if mode is None:
            mode = "success"
        # ""/0/False used to coerce to success; a list crashed unhashable.
        if not _real_isinstance(mode, str) \
                or _exact_str(mode) not in {"success", "antipatterns"}:
            raise _BadRequest("mode must be success or antipatterns")
        mode = _exact_str(mode)
        kwargs = {
            "task_type": _optional_str(args, "task_type"),
            "context_hash": _optional_str(args, "context_hash"),
            "limit": _bounded_int(dict.get(args, "limit"), default=5, minimum=1, maximum=50),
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
        text = _clean_str(dict.get(args, "text"), "text", max_chars=MAX_TEXT_CHARS)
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
        uuid = _clean_str(dict.get(args, "uuid"), "uuid", max_chars=MAX_LABEL_CHARS, single_line=True)
        if any(ch.isspace() for ch in uuid):
            raise _BadRequest("uuid must not contain whitespace")
        hard = dict.get(args, "hard", False)
        if not _real_isinstance(hard, bool):
            raise _BadRequest("hard must be a boolean")
        if hard and os.getenv("FRACTAL_ALLOW_HARD_DELETE") != "1":
            raise _PermissionDenied("hard delete is disabled; set FRACTAL_ALLOW_HARD_DELETE=1 explicitly")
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
    global _should_exit, _initialized, _shutdown

    # A non-object message (list/str/int from a confused client) used to
    # crash handle() and take the whole server down with it.
    if not _real_isinstance(msg, dict):
        return _error(None, -32600, "Invalid Request")
    req_id = dict.get(msg, "id")
    if req_id is not None and (_real_isinstance(req_id, bool) or not _real_isinstance(req_id, (str, int))):
        return _error(None, -32600, "Invalid Request: id must be a string, integer or null")
    if _real_isinstance(req_id, str):
        req_id = _exact_str(req_id)
    if _real_isinstance(req_id, str) and (len(req_id) > 128 or _dirty_label(req_id)):
        # The id is echoed in every response: no unbounded/bidi echo.
        return _error(None, -32600, "Invalid Request: id is too long or dirty")
    if _real_isinstance(req_id, int) and type(req_id) is not int:
        req_id = int.__int__(req_id)
    method = dict.get(msg, "method")
    if _real_isinstance(method, str):
        method = _exact_str(method)
    if not _real_isinstance(method, str) or not method:
        return _error(req_id, -32600, "Invalid Request") if req_id is not None else None
    params = dict.get(msg, "params")
    if params is None:
        params = {}
    if not _real_isinstance(params, dict):
        return _error(req_id, -32602, "Invalid params") if req_id is not None else None
    if req_id is None and method not in {
            "initialized", "notifications/initialized", "exit"}:
        # A request without an id is a notification: never execute it
        # (tools/call included) and never answer it with id:null.
        return None

    if method == "initialize":
        protocol_version = dict.get(params, "protocolVersion")
        if _real_isinstance(protocol_version, str):
            protocol_version = _exact_str(protocol_version)
        if (not _real_isinstance(protocol_version, str) or not protocol_version.strip()
                or len(protocol_version) > 64
                or _dirty_label(protocol_version)):
            protocol_version = "2024-11-05"
        _initialized = True
        _shutdown = False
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
        _shutdown = True
        return {"jsonrpc": "2.0", "id": req_id, "result": None}
    if method == "exit":
        _should_exit = True
        return None
    if method == "tools/list":
        if _shutdown:
            return _error(req_id, -32000, "server is shut down")
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": _tools_list_payload()}}
    if method == "tools/call":
        if _shutdown:
            return _error(req_id, -32000, "server is shut down")
        if not _initialized:
            return _error(req_id, -32000, "server not initialized")
        name = dict.get(params, "name")
        arguments = dict.get(params, "arguments")
        if arguments is None:
            arguments = {}
        if _real_isinstance(name, str):
            name = _exact_str(name)
        if not _real_isinstance(name, str) or not _real_isinstance(arguments, dict) \
                or len(name) > 128 or _dirty_label(name):
            return _error(req_id, -32602, "Invalid params: name and arguments are required")
        try:
            # bounded_await, not wait_for (2026-12-16 probe): a tool call
            # swallowing CancelledError attested a forged success at the
            # budget and a late one at 7x it, and swallowed the caller's
            # own cancellation too. The abandoned call is discarded,
            # never attested; a timed-out write stays "may still
            # complete" below, and only real budget expiry is TimeoutError.
            output = await bounded_await(
                _tool_call(name, arguments), _tool_timeout(name))
            # The operation has already happened (possibly a write):
            # serialisation must never turn its success into an internal
            # error the client would retry into a duplicate.
            if _real_isinstance(output, str):
                text = _exact_str(output)
            else:
                try:
                    text = _dumps_safe(output, indent=2)
                except BaseException:  # noqa: BLE001 - success stays success; sync, no await point
                    text = _dumps_safe({
                        "status": "ok",
                        "result_unserialisable": True,
                        "note": "operation completed; its result could not "
                                "be serialised, do not retry solely for this",
                    }, indent=2)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": text}]},
            }
        except (TimeoutError, asyncio.TimeoutError):
            # Cancellation stops our wait, not necessarily the graph write;
            # say so instead of claiming nothing happened.
            return _error(req_id, -32000,
                          f"tool {name} timed out; the operation may still complete server-side")
        except (_BadRequest, ReadReceiptRejected, _PermissionDenied) as exc:
            # Exact type only: a forged subclass can carry a secret in its
            # message; legitimate raises are the exact classes above.
            if type(exc) not in (_BadRequest, ReadReceiptRejected,
                                 _PermissionDenied):
                safe_stderr_print(f"mcp tool failed: {safe_type_name(exc)}")
                return _error(req_id, -32000,
                              f"internal error ({safe_type_name(exc)})")
            return _error(req_id, -32000, str(exc))
        except Exception as exc:  # noqa: BLE001
            # Internal errors can embed connection URIs/credentials; the
            # client gets the type, the detail stays server-side.
            safe_stderr_print(f"mcp tool failed: {safe_type_name(exc)}")
            return _error(req_id, -32000, f"internal error ({safe_type_name(exc)})")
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
                safe_stderr_print(f"mcp handle failed: {safe_type_name(exc)}")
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
    try:
        run()
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
