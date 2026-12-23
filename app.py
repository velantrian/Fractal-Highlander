import asyncio
import hmac
import io
import logging
import os
import re
import stat as stat_module
import unicodedata
from email.utils import formatdate
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.jobs import cleanup_old_jobs, create_upload_job, finish_upload_job, get_upload_job, set_job_timing, update_upload_job
from core.adaptive_answer import AnswerStatus, VerificationLedger, classify, verify_in_background
from core.answer_verifier import make_evidence_verifier
from core.conversation_buffer import clear_user_buffer
from core.cancellation import cancel_requests
from core.driver_bounds import bounded_await
from core.graphiti_client import get_graphiti_client
from core.erasure_guard import erase_node, last_erasure_at, read_erasure_state, visible_node
from core.instance import get_instance_user_id, require_instance_user_id
from core.memory_ops import clear_recent_memories
from core.task_registry import drain, spawn
from experience import ExperienceIngestRequest
from experience.retrieval import get_antipatterns, get_success_patterns
from experience.writer import ingest_experience
from knowledge.ingest import ingest_text_document, resolve_group_id
from knowledge.retrieval import search_knowledge

if TYPE_CHECKING:
    from graphiti_core import Graphiti

logger = logging.getLogger(__name__)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, HOLES=40/40) escaped
    # verbatim with its message -- replacing the honest 503 health
    # body, 504/502 transcription errors, adaptive plain-reply
    # fallback, upload-spawn 503 and recorded upload-job error, and
    # crashing lifespan drain / a completed chat reply; a
    # logger-raised CancelledError also impersonated genuine outer
    # cancellation. Same guard as core.safe_graphiti/queries.
    # The logger call itself is sync with no await point, so no
    # genuine cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001
        pass
static_dir = Path(__file__).parent / "static"

_TRANSCRIBE_TIMEOUT_SECONDS = 120.0
# Health must answer fast or it is itself the outage; diagnostics is an
# interactive read. Both were raw unbounded execute_query (2026-12-16
# probe): a hanging driver hung /health forever, one swallowing
# CancelledError attested a forged healthy/diagnostic result after any
# budget, a driver TimeoutError leaked its bolt URI, and a self-cancel
# masqueraded as the caller being cancelled.
_HEALTH_TIMEOUT_SECONDS = 5.0
_DIAGNOSTICS_TIMEOUT_SECONDS = 30.0


async def _bounded_driver_query(graphiti, cypher, timeout, **params):
    """One driver query through bounded_await; clean errors only.

    TimeoutError means real budget expiry only; every driver failure
    (sync raise, driver TimeoutError, self-cancel, hostile records
    access by the caller is the caller's to contain) is a clean
    RuntimeError with no driver message. Outer cancellation propagates.
    """
    try:
        awaitable = graphiti.driver.execute_query(cypher, **params)
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and cancel_requests(current) > 0:
            raise
        raise RuntimeError("driver query failed") from None
    except Exception:
        raise RuntimeError("driver query failed") from None
    try:
        return await bounded_await(awaitable, timeout)
    except TimeoutError:
        raise
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and cancel_requests(current) > 0:
            raise
        raise RuntimeError("driver query failed") from None
    except Exception:
        raise RuntimeError("driver query failed") from None

# Blank glyphs render as nothing yet are not whitespace/Cf, so strip() and
# the old Cf-only visible check attested them as content/identity:
# braille blank, Hangul fillers, object replacement, CGJ, Khmer fillers.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159"
)

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))



# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base
# yet are category Mc, so a virama suffix minted a twin identifier.
from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible_char(c: str) -> bool:
    o = ord(c)
    return (
        c in _BLANK_GLYPHS
        or c in _FORMAT_MN
        or c in _MC_VIRAMAS
        or unicodedata.category(c) in {"Co", "Cn", "Cf", "Cs", "Me"}
        or 0xFE00 <= o <= 0xFE0F  # variation selectors
        or 0xE0100 <= o <= 0xE01EF
        or 0x180B <= o <= 0x180D  # Mongolian variation selectors
    )


def _has_visible(value: str) -> bool:
    """True only with a visible L/N/S/P base (emoji/Cyrillic/café kept).

    Breaks at the first visible char, so normal prose is O(prefix); only
    invisible-only input (bounded by field max_length) scans in full.
    """
    for c in value:
        if c not in _BLANK_GLYPHS and unicodedata.category(c)[0] in "LNSP":
            return True
    return False


def _clean_identifier(value: str) -> str | None:
    """Identifier/label that cannot mint an invisible twin partition.

    Refuses blank/private-use/noncharacter/format/variation-selector
    glyphs, whitespace, and NFKC twins (fullwidth/NFD spellings rendering
    as the honest id); requires a visible L/N/S base.
    """
    if type(value) is not str or not value:
        return None
    if unicodedata.normalize("NFKC", value) != value:
        return None
    has_base = False
    for c in value:
        if c.isspace() or _is_invisible_char(c):
            return None
        # Identity base is L/N/So only: a bare "$"/"+" (Sc/Sm) attested
        # a phantom identifier; "$100"/emoji keep their real base.
        if c not in _BLANK_GLYPHS and (
            unicodedata.category(c)[0] in "LN"
            or unicodedata.category(c) == "So"
        ):
            has_base = True
    return value if has_base else None


def _clean_label(value: str) -> str | None:
    """Provenance label: spaces inside stay, invisible twins do not."""
    if type(value) is not str or not value.strip():
        return None
    if unicodedata.normalize("NFKC", value) != value:
        return None
    if any(_is_invisible_char(c) or unicodedata.category(c) in {"Cc", "Zl", "Zp"}
           for c in value):
        return None
    # A provenance label is identity, not prose: "..."/"$" alone must
    # not attest one, though they stay visible as chat content.
    return value if any(
        c not in _BLANK_GLYPHS
        and (unicodedata.category(c)[0] in "LN"
             or unicodedata.category(c) == "So")
        for c in value
    ) else None



# --- Public static assets: allowlist + fd-pinned serving ------------------
# Identity-only denial (same inode as the current graph_data.json) left
# copies, backups, dotfiles and orphaned hardlink aliases public: after
# a re-export (atomic replace) or canonical deletion, hard.json/backup
# .json/.env/app.js.bak in static/ were served without a token, and a
# check-then-reopen race let a swapped symlink serve the graph (probed
# 2026-12-16). Now: only public asset types, no dotfiles, no JSON, no
# symlinks (O_NOFOLLOW at every component), no hardlinked files
# (st_nlink > 1), content sniffed so a JSON-shaped copy renamed to an
# asset name is refused, and the body streams from the very fd that was
# checked (fstat on the fd), so a later path swap cannot change it.
_PUBLIC_ASSET_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".avif": "image/avif",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
}
_ASSET_MAGIC = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF8",),
    ".ico": (b"\x00\x00\x01\x00",),
    ".woff": (b"wOFF",),
    ".woff2": (b"wOF2",),
    ".ttf": (b"\x00\x01\x00\x00", b"true", b"ttcf"),
    ".otf": (b"OTTO",),
}
# A JSON object/array-of-objects prefix is never a legitimate html/css/
# js asset start; it is exactly what a renamed graph copy looks like.
_JSON_ASSET_PREFIX = re.compile(rb"(?:\{\s*[\"']|\[\s*\{)")


def _asset_content_ok(ext: str, head: bytes) -> bool:
    if ext in _ASSET_MAGIC:
        return head.startswith(_ASSET_MAGIC[ext])
    if ext == ".webp":
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext == ".avif":
        return head[4:8] == b"ftyp" and head[8:12] in (b"avif", b"avis")
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    if ext == ".svg":
        return stripped.startswith(b"<")
    return not _JSON_ASSET_PREFIX.match(stripped)


def _open_no_follow(directory, parts: list[str]):
    """Open directory/parts component-wise with O_NOFOLLOW.

    Returns (fd, fstat) for a regular file, or None. The directory
    itself is operator configuration and may be a symlink; everything
    below it may not. Null bytes / separators in a component refuse
    cleanly instead of raising ValueError into a 500.
    """
    if not parts or any(
        not part or part in {".", ".."} or "\x00" in part or "/" in part
        or "\\" in part
        for part in parts
    ):
        return None
    try:
        root = Path(directory).resolve()
        dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    except (OSError, RuntimeError, ValueError):
        return None
    try:
        for part in parts[:-1]:
            next_fd = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=dir_fd)
            os.close(dir_fd)
            dir_fd = next_fd
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except (OSError, ValueError):
        return None
    finally:
        os.close(dir_fd)
    try:
        st = os.fstat(fd)
    except OSError:
        os.close(fd)
        return None
    if not stat_module.S_ISREG(st.st_mode):
        os.close(fd)
        return None
    return fd, st


def _open_public_asset(directory, parts: list[str]):
    """Allowlisted public asset, or None (see block comment above)."""
    if not parts or any(part.startswith(".") for part in parts):
        return None
    ext = Path(parts[-1]).suffix.lower()
    if ext not in _PUBLIC_ASSET_TYPES or not Path(parts[-1]).stem:
        return None
    opened = _open_no_follow(directory, parts)
    if opened is None:
        return None
    fd, st = opened
    try:
        # A hardlink alias keeps st_nlink > 1 even after the canonical
        # graph is replaced/deleted; legitimate assets are single-link.
        # Belt: never the graph inode itself, under any name.
        try:
            graph_stat = os.stat(Path(directory) / "graph_data.json")
        except OSError:
            graph_stat = None
        if (
            st.st_nlink != 1
            or (graph_stat is not None and (st.st_dev, st.st_ino)
                == (graph_stat.st_dev, graph_stat.st_ino))
            or not _asset_content_ok(ext, os.pread(fd, 512, 0))
        ):
            os.close(fd)
            return None
    except OSError:
        os.close(fd)
        return None
    return fd, st


def _fd_response(fd, st, filename: str, method: str = "GET",
                 request_headers=(), extra_headers=None) -> Response:
    """Stream a checked fd; the path is never re-opened (no TOCTOU)."""
    ext = Path(filename).suffix.lower()
    etag = f'"{st.st_ino:x}-{st.st_mtime_ns:x}-{st.st_size:x}"'
    headers = {
        "content-type": _PUBLIC_ASSET_TYPES.get(ext, "application/json"),
        "content-length": str(st.st_size),
        "etag": etag,
        "last-modified": formatdate(st.st_mtime, usegmt=True),
        **(extra_headers or {}),
    }
    for key, value in request_headers:
        if key.lower() == b"if-none-match":
            candidates = [c.strip().removeprefix("W/")
                          for c in value.decode("latin-1").split(",")]
            if etag in candidates or "*" in candidates:
                os.close(fd)
                return Response(status_code=304,
                                headers={"etag": etag,
                                         **(extra_headers or {})})
            break
    if method == "HEAD":
        os.close(fd)
        return Response(status_code=200, headers=headers)

    async def stream():
        file = os.fdopen(fd, "rb")
        try:
            while chunk := await asyncio.to_thread(file.read, 64 * 1024):
                yield chunk
        finally:
            file.close()

    return StreamingResponse(stream(), status_code=200, headers=headers)


class FractalStaticFiles(StaticFiles):
    """Serve only allowlisted public UI assets, from a checked fd.

    graph_data.json (and any copy/alias of it) is never reachable
    here; it lives behind the token route /visualization/graph_data
    .json. Symlinked assets are refused (fail closed): deploy real
    files in static/.
    """

    async def get_response(self, path: str, scope) -> Response:
        method = scope.get("method", "GET")
        if method not in {"GET", "HEAD"}:
            return Response(status_code=405)
        if "\x00" in path or "\\" in path:
            return Response(status_code=404)
        parts = [part for part in path.split("/") if part]
        opened = _open_public_asset(self.directory, parts)
        if opened is None:
            return Response(status_code=404)
        fd, st = opened
        return _fd_response(fd, st, parts[-1], method,
                            scope.get("headers", []))

def _api_token() -> str:
    token = (os.getenv("FRACTAL_API_TOKEN") or "").strip()
    # An invisible-only "token" attested a configured API, and an
    # invisible suffix minted a different credential than the one the
    # owner sees in config. Dirty config fails closed as unconfigured.
    if not token or _clean_identifier(token) is None:
        return ""
    return token


async def require_api_token(authorization: str | None = Header(default=None)) -> None:
    """Fail closed for every data-bearing route."""
    configured = _api_token()
    if not configured:
        raise HTTPException(
            status_code=503,
            detail="FRACTAL_API_TOKEN is not configured; protected API is disabled",
        )
    if not hmac.compare_digest(
        (authorization or "").encode("utf-8"), f"Bearer {configured}".encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")


def _owner(requested_user_id: str | None = None) -> str:
    """Use the configured owner unless a caller explicitly supplies an identity.

    Explicit identity remains useful for API clients and tests, but it may never
    select a different tenant. Browser UI and MCP do not need to know the owner id.
    """
    if requested_user_id is None:
        return get_instance_user_id()
    try:
        return require_instance_user_id(requested_user_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def _max_upload_bytes() -> int:
    """Garbage env must not 500 every upload; clamp to a sane range."""
    try:
        value = int(os.getenv("FRACTAL_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    except ValueError:
        return 10 * 1024 * 1024
    return max(1, min(100 * 1024 * 1024, value))


async def get_graphiti_dep() -> "Graphiti":
    return await get_graphiti_client().ensure_ready()


async def run_ingest_job(
    job_id: str,
    content: str,
    source_description: str | None,
    memory_type: str,
    user_id: str,
    expected_revision: int,
) -> None:
    try:
        graphiti = await get_graphiti_client().ensure_ready()
        set_job_timing(job_id, "ingest_started_at", datetime.now(timezone.utc), owner_id=user_id)

        result = await ingest_text_document(
            graphiti,
            content,
            source_description=source_description or "uploaded_file",
            user_id=user_id,
            group_id=resolve_group_id(memory_type),
            job_id=job_id,
            expected_revision=expected_revision,
        )

        set_job_timing(job_id, "ingest_finished_at", datetime.now(timezone.utc), owner_id=user_id)

        finish_upload_job(job_id, result, owner_id=user_id)
    except Exception as exc:  # noqa: BLE001
        update_upload_job(
            job_id,
            owner_id=user_id,
            stage="error",
            completeness="unknown",
            error=safe_type_name(exc),
        )
        # Type only: exception text can carry provider payloads/secrets.
        _safe_log("error", "Upload job %s failed: %s", job_id, safe_type_name(exc))


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_old_jobs()
    yield
    done, cancelled = await drain(timeout=30.0)
    if done or cancelled:
        _safe_log("info", 
            "Background task drain complete",
            extra={"done": done, "cancelled": cancelled},
        )


def _docs_enabled() -> bool:
    return (os.getenv("FRACTAL_ENABLE_DOCS") or "").strip() == "1"


# Fail closed like the data routes: the OpenAPI schema maps every memory
# endpoint, so /docs, /redoc and /openapi.json exist only when the owner
# explicitly opts in with FRACTAL_ENABLE_DOCS=1.
app = FastAPI(
    title="Fractal Memory API",
    description="Local single-tenant Graphiti-backed memory service.",
    version="2.1.0",
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled() else None,
    redoc_url="/redoc" if _docs_enabled() else None,
    openapi_url="/openapi.json" if _docs_enabled() else None,
)
# --- Request body caps + early auth, enforced before parsing -------------
# Field caps alone did not bound the wire: a 300k /chat body (cap 100k
# chars) was fully parsed before validation, and a multipart /upload
# spooled to disk before the handler's 413 (probed 2026-12-16). This
# pure-ASGI guard refuses by Content-Length up front and counts
# streamed (chunked / lying-length) bodies as they pass, without
# buffering: the app still streams, the guard only stops it early.
# JSON text fields are budgeted at 12 wire bytes/char: the worst legal
# JSON encoding of one char is a \\uXXXX surrogate pair (astral chars;
# BMP \\uXXXX is 6, 4-byte UTF-8 emoji/CJK is 4). At 2 bytes/char a
# legal at-cap message of emoji/CJK/escaped JSON was 413'd (probed
# 2026-12-16); the char cap remains the real boundary, and early auth
# below means only the token holder can spend the larger wire budget.
# Multipart is budgeted at 64 KiB over the file cap (boundary + fields).
_MULTIPART_OVERHEAD = 64 * 1024
_BODY_CAPS = {
    "/chat": 100_000 * 12 + 16 * 1024,
    "/remember": 1_000_000 * 12 + 64 * 1024,
    "/experience/ingest": 16_000_000 * 2 + 4 * 1024 * 1024,
    "/transcribe": 25 * 1024 * 1024 + _MULTIPART_OVERHEAD,
    "/delete": 16 * 1024,
    "/buffer/clear": 16 * 1024,
    "/clear_memory": 16 * 1024,
}
_DEFAULT_BODY_CAP = 1024 * 1024
# No GET/HEAD route reads a body; anything beyond this is abuse/noise.
_GET_BODY_CAP = 16 * 1024


def _body_limit_for(path: str) -> int:
    normalized = "/" + path.strip("/") if path.strip("/") else "/"
    if normalized == "/upload":
        return _max_upload_bytes() + _MULTIPART_OVERHEAD
    return _BODY_CAPS.get(normalized, _DEFAULT_BODY_CAP)


class _BodyTooLarge(Exception):
    pass


class BodyLimitMiddleware:
    """Early 413 for over-cap bodies, before FastAPI parses anything.

    Chunked / lying-length bodies that cross the cap mid-stream used
    to surface as Starlette's 400 "error parsing the body": the flag
    set here rewrites that response to an honest 413. GET/HEAD bodies
    are capped by Content-Length and otherwise ignored (never pulled
    from the client), instead of being drained without a limit.
    """

    _REJECT_BODY = b'{"detail":"request body too large"}'

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "")
        limit = (_GET_BODY_CAP if method in {"GET", "HEAD"}
                 else _body_limit_for(scope.get("path", "")))
        for key, value in scope.get("headers", []):
            if key.lower() == b"content-length":
                try:
                    declared = int(value)
                except (TypeError, ValueError):
                    continue  # untrustworthy: the counting wrapper decides
                if declared > limit:
                    await self._reject(send)
                    return

        if method in {"GET", "HEAD"}:
            # Ignore the body entirely: the app sees an empty request
            # and a disconnect that never fires, so nothing is drained.
            delivered = False

            async def ignoring_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {"type": "http.request", "body": b"",
                            "more_body": False}
                await asyncio.Event().wait()  # until cancelled by caller
                return {"type": "http.disconnect"}

            await self.app(scope, ignoring_receive, send)
            return

        seen = 0
        too_large = False
        response_started = False
        rewritten = False
        rewrite_finished = False

        async def counting_receive():
            nonlocal seen, too_large
            message = await receive()
            if message.get("type") == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    too_large = True
                    scope["fractal_body_too_large"] = True
                    raise _BodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal response_started, rewritten, rewrite_finished
            if too_large and not response_started:
                # The app caught _BodyTooLarge while parsing and is
                # answering 400; the honest answer is 413.
                if message.get("type") == "http.response.start":
                    rewritten = True
                    response_started = True
                    await send({
                        "type": "http.response.start", "status": 413,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length",
                             str(len(self._REJECT_BODY)).encode()),
                        ],
                    })
                    return
                if message.get("type") == "http.response.body":
                    if not rewrite_finished:
                        rewrite_finished = True
                        await send({"type": "http.response.body",
                                    "body": self._REJECT_BODY})
                    return
                return
            if rewritten:
                if message.get("type") == "http.response.body" \
                        and not rewrite_finished:
                    rewrite_finished = True
                    await send({"type": "http.response.body",
                                "body": self._REJECT_BODY})
                return  # swallow the app's original error body/trailers
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, counting_receive, tracking_send)
        except _BodyTooLarge:
            if rewritten and not rewrite_finished:
                await send({"type": "http.response.body",
                            "body": self._REJECT_BODY})
            elif not response_started:
                await self._reject(send)
            # else: response already streaming; nothing honest to send.

    @classmethod
    async def _reject(cls, send):
        await send({
            "type": "http.response.start", "status": 413,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length", str(len(cls._REJECT_BODY)).encode())],
        })
        await send({"type": "http.response.body", "body": cls._REJECT_BODY})


# Protected routes: exact paths plus path-parameter prefixes. Public
# surface stays public (/, /health, /static/*, the visualization page,
# docs when the owner enabled them); unknown paths fall through to the
# router's 404, so existence semantics do not change.
_PROTECTED_EXACT = frozenset({
    "/chat", "/remember", "/upload", "/transcribe", "/delete",
    "/buffer/clear", "/clear_memory", "/knowledge/search",
    "/answer-stats", "/visualization/graph_data.json",
})
_PROTECTED_PREFIXES = (
    "/upload/status/", "/persist/", "/answer/", "/experience/",
    "/diagnostics/",
)


class EarlyAuthMiddleware:
    """Token check before routing/parsing, not after the body is read.

    FastAPI dependencies run after body parsing, so a no-auth POST
    /chat (200k), /upload (500k) or /experience/ingest (5 MB) pulled
    the whole body before answering 401 (probed 2026-12-16). This
    pure-ASGI guard answers 401/503 without touching receive; the
    route dependencies stay as the second line. It sits inside
    BodyLimitMiddleware, so an honestly-declared over-cap body still
    gets its cheap 413 first, also without being pulled.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        normalized = "/" + path.strip("/") if path.strip("/") else "/"
        if normalized not in _PROTECTED_EXACT and not normalized.startswith(
                _PROTECTED_PREFIXES):
            await self.app(scope, receive, send)
            return
        configured = _api_token()
        if not configured:
            await self._reject(
                send, 503,
                "FRACTAL_API_TOKEN is not configured; protected API is disabled")
            return
        values = [value for key, value in scope.get("headers", [])
                  if key.lower() == b"authorization"]
        expected = f"Bearer {configured}".encode("utf-8")
        if len(values) != 1 or not hmac.compare_digest(values[0], expected):
            await self._reject(send, 401, "invalid or missing bearer token")
            return
        await self.app(scope, receive, send)

    @staticmethod
    async def _reject(send, status: int, detail: str):
        body = JSONResponse(status_code=status,
                            content={"detail": detail}).body
        await send({
            "type": "http.response.start", "status": status,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode())],
        })
        await send({"type": "http.response.body", "body": body})

class SecurityHeadersMiddleware:
    """Browser-surface headers (pure ASGI: no BaseHTTPMiddleware streaming traps).

    The UI keeps the API token in sessionStorage, so script execution is the
    whole game: HTML pages get a CSP with no 'unsafe-inline' at all
    (JS/CSS live in /static/*; only the visualization page may load the
    SRI-pinned D3 7.9.0 from cdnjs). /docs is exempt from CSP (Swagger UI loads CDN assets) but
    still gets the framing/sniffing guards. API/HTML responses are no-store
    so memory content is not cached by intermediaries or the browser.
    """

    _CSP_BASE = (
        "default-src 'none'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; media-src 'self' blob:; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'; "
        "object-src 'none'; worker-src 'none'"
    )

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", [])
                           if k.lower() not in (b"x-content-type-options", b"x-frame-options",
                                                b"referrer-policy", b"permissions-policy",
                                                b"content-security-policy", b"cache-control")]
                headers += [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                    (b"permissions-policy", b"camera=(), geolocation=(), microphone=(self)"),
                ]
                is_html = path == "/" or path.endswith(".html")
                if is_html:
                    script_src = "'self' https://cdnjs.cloudflare.com" if "visualization" in path else "'self'"
                    csp = f"script-src {script_src}; " + self._CSP_BASE
                    headers.append((b"content-security-policy", csp.encode()))
                # Static JS/CSS may revalidate; everything else (HTML, API
                # JSON with memory content) must not be stored.
                cache = b"no-cache" if path.startswith("/static/") and not is_html else b"no-store"
                headers.append((b"cache-control", cache))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


# Outermost first: security headers, body caps, early auth, router.
app.add_middleware(EarlyAuthMiddleware)
app.add_middleware(BodyLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
app.mount("/static", FractalStaticFiles(directory=static_dir), name="static")


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request: Request, exc: RequestValidationError):
    """422 without echoing the caller's payload back (noise + leak surface:
    a 5 MB rejected message must not return as a 5 MB error body)."""
    # Bound the echo itself: loc carries attacker-chosen field names, so a
    # 200 KB extra key (or 5,000 of them) must not return as a 200-444 KB
    # error body. Cap error count, loc item and msg lengths.
    errors = exc.errors()
    detail = [
        {
            "type": str(err.get("type"))[:64],
            "loc": [
                item if isinstance(item, int) else str(item)[:64]
                for item in (err.get("loc") or ())
            ][:8],
            "msg": str(err.get("msg"))[:200],
        }
        for err in errors[:20]
    ]
    if len(errors) > 20:
        detail.append({"type": "truncated", "loc": [], "msg": f"{len(errors) - 20} more errors omitted"})
    return JSONResponse(status_code=422, content={"detail": detail})


# Cc except \n \t \r.
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _require_nonblank(value: str) -> str:
    # Invisible-only input reached the LLM/DB as an empty turn: zero-width
    # /bidi format chars first, then blank glyphs that are neither
    # whitespace nor Cf (braille blank, Hangul fillers, private-use,
    # noncharacters, tag chars, combining-only). Require a visible
    # L/N/S/P base; raw control chars likewise refused, \n \t \r stay.
    # _has_visible breaks at the first visible char, so a 1M-char
    # remember payload costs a prefix scan, not a full category pass.
    if _CONTROL_CHARS.search(value):
        raise ValueError("must not contain control characters")
    if not _has_visible(value):
        raise ValueError("must not be blank")
    return value


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=100_000)
    user_id: str | None = Field(default=None, min_length=1, max_length=128)

    _message_nonblank = field_validator("message")(_require_nonblank)


class ChatResponse(BaseModel):
    reply: str
    duration_ms: float | None = None
    timing: dict | None = None
    # Background save is not confirmed at response time: poll GET /persist/{persist_id}.
    persist_id: str | None = None
    persist_status: str | None = None
    # Adaptive-answer honesty fields: provisional is never verified; poll
    # GET /answer/{answer_id}. All None when the feature flag is off or the
    # routing core failed (fallback reply is not masked as checked).
    answer_id: str | None = None
    answer_status: str | None = None
    answer_route: str | None = None
    answer_label: str | None = None


class BufferClearRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str | None = Field(default=None, min_length=1, max_length=128)


class RememberRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=1_000_000)
    source_description: str | None = Field(default=None, max_length=512)
    memory_type: Literal["personal", "project", "knowledge", "experience"] | None = None
    user_id: str | None = Field(default=None, min_length=1, max_length=128)

    _text_nonblank = field_validator("text")(_require_nonblank)

    @field_validator("source_description")
    @classmethod
    def _source_clean(cls, value: str | None) -> str | None:
        # Provenance twin: "user_chat"+blank renders as the honest label
        # but partitions provenance; invisible-only attests a source.
        if value is not None and _clean_label(value) is None:
            raise ValueError("source_description must be a visible label")
        return value


class DeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uuid: str = Field(..., min_length=1, max_length=256)
    # Strict: "yes"/1 must not silently arm a destructive hard delete.
    hard: bool = Field(default=False, strict=True)

    @field_validator("uuid")
    @classmethod
    def _uuid_clean(cls, value: str) -> str:
        # "uuid"+blank targeted a parallel twin: the real node stayed
        # while delete answered for the invisible spelling.
        cleaned = _clean_identifier(value.strip())
        if cleaned is None:
            raise ValueError("uuid must be a single-line non-blank id")
        return cleaned


@app.get("/")
async def root(request: Request):
    # Same fd-pinned, no-symlink serving as /static: a symlinked
    # index.html -> graph_data.json used to serve the owner graph
    # here without a token (probed 2026-12-16).
    opened = _open_public_asset(static_dir, ["index.html"])
    if opened is not None:
        fd, st = opened
        return _fd_response(fd, st, "index.html", request.method,
                            request.headers.raw)
    if not os.path.lexists(static_dir / "index.html") and _docs_enabled():
        return RedirectResponse(url="/docs")
    raise HTTPException(status_code=404, detail="UI not found")


@app.get("/visualization/visualization.html", include_in_schema=False)
async def visualization_view(request: Request):
    opened = _open_public_asset(static_dir, ["visualization.html"])
    if opened is None:
        raise HTTPException(status_code=404, detail="visualization view not found")
    fd, st = opened
    return _fd_response(fd, st, "visualization.html", request.method,
                        request.headers.raw)


@app.get(
    "/visualization/graph_data.json",
    include_in_schema=False,
    dependencies=[Depends(require_api_token)],
)
async def visualization_data(request: Request):
    # Open once, no symlink, and check erasure freshness on the same
    # fd that will be served (no stat-then-reopen race).
    opened = _open_no_follow(static_dir, ["graph_data.json"])
    if opened is None:
        raise HTTPException(
            status_code=404,
            detail="graph_data.json not generated; run python main.py viz-export",
        )
    fd, st = opened
    try:
        graphiti = await get_graphiti_dep()
        latest = await last_erasure_at(graphiti)
    except BaseException:
        os.close(fd)
        raise
    if latest is not None and st.st_mtime < latest.timestamp():
        os.close(fd)
        raise HTTPException(status_code=409, detail="graph export predates an erasure; export it again")
    return _fd_response(fd, st, "graph_data.json", request.method,
                        request.headers.raw,
                        extra_headers={"Cache-Control": "no-store"})


@app.get("/health", tags=["System"])
async def health_check():
    try:
        graphiti = await get_graphiti_dep()
        result = await _bounded_driver_query(
            graphiti, "RETURN 1 AS ok", _HEALTH_TIMEOUT_SECONDS)
        healthy = bool(result.records and result.records[0]["ok"] == 1)
        # Honest HTTP status: 200-while-unhealthy fools load balancers and
        # uptime checks; the UI reads the JSON body either way.
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={
                "status": "healthy" if healthy else "unhealthy",
                "neo4j": "connected" if healthy else "query_failed",
            },
        )
    except Exception as exc:  # noqa: BLE001
        _safe_log("warning", "Health check failed: %s", safe_type_name(exc))
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "neo4j": "disconnected"},
        )


@app.post("/transcribe", tags=["Chat"], dependencies=[Depends(require_api_token)])
async def transcribe_audio(file: UploadFile = File(...)):
    from core.llm import get_async_client

    client = get_async_client()
    if not client:
        raise HTTPException(status_code=503, detail="LLM client unavailable")

    # Read at most cap+1: checking size after an unbounded read is no bound.
    raw = await file.read(25 * 1024 * 1024 + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="empty audio file")
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="audio file too large")

    audio = io.BytesIO(raw)
    audio.name = Path(file.filename or "voice.webm").name[:128] or "voice.webm"
    model = (os.getenv("WHISPER_MODEL") or os.getenv("TRANSCRIBE_MODEL") or "").strip() or "whisper-1"
    if len(model) > 128 or _clean_identifier(model) is None:
        raise HTTPException(status_code=503, detail="transcription model misconfigured")
    try:
        # Bounded: a hung provider must not hold the request (and the
        # 25 MB buffer) forever. bounded_await, not wait_for
        # (2026-12-16 probe): a provider swallowing CancelledError
        # attested a forged transcript after the budget and a looping
        # one held the request past it; a provider TimeoutError /
        # self-cancel masqueraded as budget expiry / outer cancel.
        # bounded_await's TimeoutError is only real expiry (504);
        # provider failure is RuntimeError (honest 502); outer
        # cancellation still propagates.
        response = await bounded_await(
            client.audio.transcriptions.create(
                model=model,
                file=audio,
                language="ru",
            ),
            _TRANSCRIBE_TIMEOUT_SECONDS,
        )
        return {"text": getattr(response, "text", None) or ""}
    except TimeoutError as exc:
        _safe_log("error", "Transcription timed out")
        raise HTTPException(status_code=504, detail="transcription provider timed out") from exc
    except Exception as exc:  # noqa: BLE001
        _safe_log("error", "Transcription failed: %s", safe_type_name(exc))
        raise HTTPException(status_code=502, detail="transcription provider failed") from exc


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    dependencies=[Depends(require_api_token)],
)
async def chat(req: ChatRequest):
    user_id = _owner(req.user_id)
    request_id = str(uuid4())[:8]
    started = perf_counter()

    graphiti = await get_graphiti_dep()
    from core.llm import get_async_client
    from core.memory_ops import MemoryOps
    from simple_chat_agent import SimpleChatAgent

    llm_client = get_async_client()
    if not llm_client:
        raise HTTPException(status_code=503, detail="LLM client unavailable")

    agent = SimpleChatAgent(llm_client, MemoryOps(graphiti, user_id))
    # Classify BEFORE the reply: the route must change the work
    # (recall budget/context/effort), not label it afterwards.
    classify_started = perf_counter()
    decision = _adaptive_decision(req.message)
    classify_ms = (perf_counter() - classify_started) * 1000
    answer_started = perf_counter()
    reply, _, context_result = await agent.answer_core(
        req.message, route=decision.route if decision else None
    )
    answer_ms = (perf_counter() - answer_started) * 1000
    total_ms = (perf_counter() - started) * 1000

    _safe_log("info", 
        "Chat completed",
        extra={"request_id": request_id, "user_id": user_id, "duration_ms": total_ms},
    )
    evidence_text = ""
    if context_result is not None and context_result.receipt is not None \
            and context_result.receipt.status == "OK":
        # Evidence-eligible subset only: prior assistant replies and chat
        # summaries stay in the prompt for continuity but must never
        # confirm a new answer (self-confirmation loop).
        candidate = getattr(context_result, "evidence_text", "")
        evidence_text = candidate if type(candidate) is str else ""
    envelope = _adaptive_envelope(req.message, reply, evidence_text=evidence_text, decision=decision)
    return ChatResponse(
        reply=reply,
        duration_ms=total_ms,
        timing={"answer_ms": answer_ms, "total_ms": total_ms,
                    "classify_ms": classify_ms},
        persist_id=agent.last_persist_id,
        persist_status=_persist_status(agent.last_persist_id, user_id),
        answer_id=envelope.answer_id if envelope else None,
        answer_status=envelope.status.value if envelope else None,
        answer_route=envelope.route.value if envelope else None,
        answer_label=envelope.presentation_label if envelope else None,
    )


_answer_ledger = VerificationLedger()
_adaptive_errors = 0


def _adaptive_enabled() -> bool:
    value = (os.getenv("ADAPTIVE_ANSWER_CHAT") or "1").strip()
    # "off"+blank rendered as off yet enabled the feature; dirty config
    # fails closed instead of attesting the spelling the owner sees.
    if _clean_identifier(value) is None:
        return False
    return value.lower() not in {"0", "false", "off", "no"}


async def _expire_provisional(answer_id: str) -> None:
    """Background timeout: a check that never lands becomes unknown.

    Backstop only: the evidence verifier usually resolves first; this
    guarantees provisional does not stay pending forever.
    """
    await asyncio.sleep(_answer_ledger.ttl_seconds + 1.0)
    _answer_ledger.sweep_timeouts()


def _adaptive_decision(message: str):
    """Route decision before the reply, or None on flag-off/core failure.

    Failure means the plain legacy path runs and the reply carries no
    adaptive label at all — never a fabricated "checked/deep" claim.
    """
    global _adaptive_errors
    if not _adaptive_enabled():
        return None
    try:
        return classify(message)
    except Exception as exc:  # noqa: BLE001 - routing must never break chat
        _adaptive_errors += 1
        _safe_log("error", "Adaptive answer routing failed (%s); plain reply served", safe_type_name(exc))
        return None


def _adaptive_envelope(message: str, reply: str, evidence_text: str = "", decision=None):
    """Register the reply under its pre-reply decision (classify if absent).

    Provisional + real evidence text (recalled memory context) spawns the
    deterministic evidence verifier in the background: confirmed only when
    every exact claim is supported, otherwise unknown. Without evidence
    the answer stays provisional until the TTL sweep marks it unknown.
    """
    global _adaptive_errors
    if decision is None:
        decision = _adaptive_decision(message)
        if decision is None:
            return None
    try:
        envelope = _answer_ledger.submit(reply, decision)
    except Exception as exc:  # noqa: BLE001 - fallback must never break chat
        _adaptive_errors += 1
        _safe_log("error", "Adaptive answer routing failed (%s); plain reply served", safe_type_name(exc))
        return None
    if envelope.status is AnswerStatus.PROVISIONAL:
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # sync callers/tests: poll sweep still expires it
            _safe_log("warning", "No event loop; provisional expiry relies on poll sweep")
        else:
            # Each spawn isolated: a full task registry must not 500 a
            # reply that is already generated (and persisted), nor block
            # the verifier spawn. Poll sweep still expires provisional.
            jobs = [(_expire_provisional(envelope.answer_id),
                     f"answer-expire:{envelope.answer_id}")]
            if evidence_text.strip():
                jobs.append((
                    verify_in_background(
                        _answer_ledger, envelope,
                        make_evidence_verifier(evidence_text),
                    ),
                    f"answer-verify:{envelope.answer_id}",
                ))
            for coro, name in jobs:
                try:
                    spawn(coro, name=name)
                except Exception as exc:  # noqa: BLE001
                    coro.close()
                    _adaptive_errors += 1
                    _safe_log("error", "Background spawn %s failed: %s", name, safe_type_name(exc))
    return envelope



def _persist_status(persist_id: str | None, user_id: str) -> str | None:
    from core import persist_outcomes

    if not persist_id:
        return None
    entry = persist_outcomes.get(persist_id, user_id=user_id)
    return entry["status"] if entry else None


@app.get("/persist/{persist_id}", tags=["Chat"], dependencies=[Depends(require_api_token)])
async def persist_outcome(persist_id: str, user_id: str | None = None):
    """Final outcome of a background write: pending/persisted/partial/failed/unknown.

    404 means the id is unknown or evicted — it is NOT evidence of success.
    """
    from core import persist_outcomes

    entry = persist_outcomes.get(persist_id, user_id=_owner(user_id))
    if entry is None:
        raise HTTPException(status_code=404, detail="persist outcome unknown or evicted")
    entry.pop("user_id", None)
    return entry


@app.get("/answer-stats", tags=["Chat"], dependencies=[Depends(require_api_token)])
async def answer_stats():
    """AV telemetry: confirmed/unknown counts and share, no answer text.

    ``confirmed_share`` is null until a check settles — an empty ledger
    is not 0% and not 100% verified.
    """
    _answer_ledger.sweep_timeouts()
    return {"ledger": _answer_ledger.stats(), "adaptive_errors": _adaptive_errors}


@app.get("/answer/{answer_id}", tags=["Chat"], dependencies=[Depends(require_api_token)])
async def answer_outcome(answer_id: str):
    """Poll adaptive-answer verification status.

    404 means unknown/evicted — NOT evidence of verification. A provisional
    answer past its TTL reads back as unknown, never as confirmed.
    """
    _answer_ledger.sweep_timeouts()
    envelope = _answer_ledger.get(answer_id)
    if envelope is None:
        raise HTTPException(status_code=404, detail="answer unknown or evicted")
    return {
        "answer_id": envelope.answer_id,
        "status": envelope.status.value,
        "route": envelope.route.value,
        "label": envelope.presentation_label,
        "evidence": list(envelope.evidence),
        "correction": envelope.correction,
    }


@app.post("/remember", tags=["Memory"], dependencies=[Depends(require_api_token)])
async def remember(req: RememberRequest):
    from core.memory_ops import MemoryOps

    user_id = _owner(req.user_id)
    graphiti = await get_graphiti_dep()
    return await MemoryOps(graphiti, user_id).remember_text(
        req.text,
        memory_type=req.memory_type,
        source_description=req.source_description or "user_chat",
    )


@app.post("/upload", tags=["Memory"], dependencies=[Depends(require_api_token)])
async def upload_file(
    file: UploadFile = File(...),
    source_description: str = Form("uploaded_file", max_length=512),
    memory_type: Literal["personal", "project", "knowledge", "experience"] = Form("knowledge"),
    user_id: str | None = Form(None, max_length=128),
):
    owner = _owner(user_id)
    if _clean_label(source_description) is None:
        raise HTTPException(status_code=400, detail="source_description must be a visible label")
    max_upload_bytes = _max_upload_bytes()
    raw = await file.read(max_upload_bytes + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="empty file")
    if len(raw) > max_upload_bytes:
        raise HTTPException(status_code=413, detail="file too large")
    if b"\x00" in raw:
        # Binary (PDF/ZIP/image) decoded as cp1251-with-replacement became
        # garbage memory. cp1251 text never contains NUL; refuse honestly.
        raise HTTPException(status_code=415, detail="binary file not supported; upload text")

    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        content = raw.decode("cp1251", errors="replace")
    if not _has_visible(content):
        # Invisible-only upload attested an ingest job / phantom memory.
        raise HTTPException(status_code=400, detail="file has no visible text")

    graphiti = await get_graphiti_dep()
    expected_revision, _ = await read_erasure_state(graphiti)
    cleanup_old_jobs()
    job_id = create_upload_job(owner_id=owner)
    if not job_id:
        raise HTTPException(status_code=500, detail="upload job could not be created")
    set_job_timing(job_id, "upload_request_started_at", datetime.now(timezone.utc),
                   owner_id=owner)

    coro = run_ingest_job(job_id, content, source_description, memory_type, owner, expected_revision)
    try:
        spawn(coro, name=f"upload:{job_id}")
    except Exception as exc:  # noqa: BLE001 - full registry must not strand a pending job
        coro.close()
        update_upload_job(
            job_id, owner_id=owner, stage="error",
            completeness="unknown", error=safe_type_name(exc),
        )
        _safe_log("error", "Upload spawn %s failed: %s", job_id, safe_type_name(exc))
        raise HTTPException(status_code=503, detail="background capacity full; retry later") from exc
    return {"job_id": job_id}


@app.get(
    "/upload/status/{job_id}",
    tags=["Memory"],
    dependencies=[Depends(require_api_token)],
)
async def upload_status(job_id: str):
    status = get_upload_job(job_id, owner_id=_owner())
    if not status:
        raise HTTPException(status_code=404, detail="job not found")
    return status


@app.post("/delete", tags=["Memory"], dependencies=[Depends(require_api_token)])
async def delete_node(req: DeleteRequest):
    if req.hard and os.getenv("FRACTAL_ALLOW_HARD_DELETE") != "1":
        raise HTTPException(status_code=403, detail="hard delete is disabled")

    owner = _owner()
    graphiti = await get_graphiti_dep()
    result = await erase_node(graphiti, uuid=req.uuid, hard=req.hard)
    if result["deleted"]:
        clear_user_buffer(owner)
        clear_recent_memories(owner)
    return {"status": "ok" if result["deleted"] else "not_found", **result}


@app.post("/buffer/clear", tags=["Memory"], dependencies=[Depends(require_api_token)])
async def clear_buffer(req: BufferClearRequest):
    user_id = _owner(req.user_id)
    return {
        "status": "ok",
        "user_id": user_id,
        "cleared": {
            "conversation_buffer": clear_user_buffer(user_id),
            "recent_memories": clear_recent_memories(user_id),
        },
    }


@app.post("/clear_memory", tags=["Memory"], dependencies=[Depends(require_api_token)])
async def clear_memory(x_fractal_confirm: str | None = Header(default=None)):
    if os.getenv("FRACTAL_ALLOW_CLEAR_ALL") != "1":
        raise HTTPException(status_code=403, detail="clear-all is disabled")
    if not hmac.compare_digest((x_fractal_confirm or "").encode("utf-8"), b"CLEAR_ALL_MEMORY"):
        raise HTTPException(status_code=400, detail="missing destructive confirmation header")

    # Online wipe cannot fence upstream writes or safely remove the ledger.
    raise HTTPException(status_code=409, detail="online clear-all is disabled; coordinated offline erasure required")


@app.get(
    "/knowledge/search",
    tags=["Knowledge"],
    dependencies=[Depends(require_api_token)],
)
async def knowledge_search(
    q: str,
    limit: int = 10,
    group_id: str | None = None,
    graphiti: "Graphiti" = Depends(get_graphiti_dep),
):
    if (
        not _has_visible(q)
        or len(q) > 10_000
        or (group_id is not None and (len(group_id) > 256 or _clean_identifier(group_id) is None))
    ):
        raise HTTPException(status_code=400, detail="query too large or blank")
    limit = max(1, min(50, limit))
    return {"items": await search_knowledge(graphiti, q, limit=limit, group_id=group_id)}


@app.post(
    "/experience/ingest",
    tags=["Experience"],
    dependencies=[Depends(require_api_token)],
)
async def experience_ingest(req: ExperienceIngestRequest):
    return await ingest_experience(await get_graphiti_dep(), req)


@app.get(
    "/experience/success",
    tags=["Experience"],
    dependencies=[Depends(require_api_token)],
)
async def experience_success(
    task_type: str | None = None,
    context_hash: str | None = None,
    limit: int = 5,
):
    if (
        task_type is not None
        and (len(task_type) > 256 or _clean_identifier(task_type) is None)
    ) or (
        context_hash is not None
        and (len(context_hash) > 256 or _clean_identifier(context_hash) is None)
    ):
        raise HTTPException(status_code=400, detail="query parameter too large or blank")
    return {
        "items": await get_success_patterns(
            await get_graphiti_dep(),
            task_type=task_type,
            context_hash=context_hash,
            limit=max(1, min(50, limit)),
        )
    }


@app.get(
    "/experience/antipatterns",
    tags=["Experience"],
    dependencies=[Depends(require_api_token)],
)
async def experience_antipatterns(
    task_type: str | None = None,
    context_hash: str | None = None,
    limit: int = 5,
):
    if (
        task_type is not None
        and (len(task_type) > 256 or _clean_identifier(task_type) is None)
    ) or (
        context_hash is not None
        and (len(context_hash) > 256 or _clean_identifier(context_hash) is None)
    ):
        raise HTTPException(status_code=400, detail="query parameter too large or blank")
    return {
        "items": await get_antipatterns(
            await get_graphiti_dep(),
            task_type=task_type,
            context_hash=context_hash,
            limit=max(1, min(50, limit)),
        )
    }


@app.get(
    "/diagnostics/memory-conflicts",
    tags=["Diagnostics"],
    dependencies=[Depends(require_api_token)],
)
async def diagnose_memory_conflicts(entity_name: str, limit: int = 20):
    if not _has_visible(entity_name) or len(entity_name) > 256:
        raise HTTPException(status_code=400, detail="entity_name too large or blank")
    graphiti = await get_graphiti_dep()
    try:
        result = await _bounded_driver_query(
            graphiti,
            """
        MATCH (e:Entity)
        WHERE toLower(e.name) CONTAINS toLower($entity_name)
          AND """ + visible_node("e") + """
        OPTIONAL MATCH (e)<-[:MENTIONS]-(ep:Episodic)
        WHERE """ + visible_node("ep") + """
        RETURN e.name AS entity_name,
               substring(coalesce(e.summary, ''), 0, 1000) AS entity_summary,
               count(ep) AS mention_count,
               collect({
                   uuid: ep.uuid,
                   content: substring(coalesce(ep.content, ep.episode_body, ''), 0, 200),
                   created_at: toString(ep.created_at),
                   group_id: ep.group_id,
                   source_description: ep.source_description
               })[0..20] AS episodes
        ORDER BY mention_count DESC
        LIMIT $limit
        """,
            _DIAGNOSTICS_TIMEOUT_SECONDS,
            entity_name=entity_name,
            limit=max(1, min(50, limit)),
        )
        return {
            "entity_name": entity_name,
            "entities_found": [
                {
                    "name": record["entity_name"],
                    "summary": record["entity_summary"],
                    # Honest total beside the capped sample: 20 shown of N.
                    "mention_count": record["mention_count"],
                    "episodes": [ep for ep in record["episodes"] if ep.get("uuid")],
                }
                for record in result.records
            ],
        }
    except TimeoutError:
        raise HTTPException(
            status_code=504, detail="diagnostics query timed out") from None
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and cancel_requests(current) > 0:
            raise
        raise HTTPException(
            status_code=502, detail="diagnostics query failed") from None
    except Exception:
        # Driver messages can carry the bolt URI and credentials; the
        # failure attests nothing and leaks nothing.
        raise HTTPException(
            status_code=502, detail="diagnostics query failed") from None
