import asyncio
import hmac
import io
import logging
import os
import re
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.jobs import cleanup_old_jobs, create_upload_job, finish_upload_job, get_upload_job, set_job_timing, update_upload_job
from core.adaptive_answer import AnswerStatus, VerificationLedger, classify, verify_in_background
from core.answer_verifier import make_evidence_verifier
from core.conversation_buffer import clear_user_buffer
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
static_dir = Path(__file__).parent / "static"


class FractalStaticFiles(StaticFiles):
    """Serve public UI assets without exposing generated owner graph data."""

    async def get_response(self, path: str, scope) -> Response:
        if path.lstrip("/") == "graph_data.json":
            return Response(status_code=404)
        return await super().get_response(path, scope)


def _api_token() -> str:
    return (os.getenv("FRACTAL_API_TOKEN") or "").strip()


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
            error=type(exc).__name__,
        )
        # Type only: exception text can carry provider payloads/secrets.
        logger.error("Upload job %s failed: %s", job_id, type(exc).__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_old_jobs()
    yield
    done, cancelled = await drain(timeout=30.0)
    if done or cancelled:
        logger.info(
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


# Cc except \n \t \r; visible = not whitespace and not a Cf format char
# (zero-width, bidi controls, BOM, word joiner, soft hyphen, ALM...).
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_VISIBLE_CHAR = re.compile(
    r"[^\s\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff]"
)


def _require_nonblank(value: str) -> str:
    # Invisible-only input (zero-width/bidi format chars) passed strip()
    # and reached the LLM/DB as an empty turn (500); raw control chars
    # (NUL etc.) likewise. Reject both at the boundary; \n \t \r stay.
    # C-speed regex scans: per-char category calls cost ~43 ms on a
    # 1M-char remember payload, these cost ~1 ms.
    if _CONTROL_CHARS.search(value):
        raise ValueError("must not contain control characters")
    if not _VISIBLE_CHAR.search(value):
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


class DeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    uuid: str = Field(..., min_length=1, max_length=256)
    # Strict: "yes"/1 must not silently arm a destructive hard delete.
    hard: bool = Field(default=False, strict=True)

    @field_validator("uuid")
    @classmethod
    def _uuid_clean(cls, value: str) -> str:
        value = value.strip()
        if not value or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ValueError("uuid must be a single-line non-blank id")
        return value


@app.get("/")
async def root():
    index = static_dir / "index.html"
    if index.exists():
        return FileResponse(index)
    if _docs_enabled():
        return RedirectResponse(url="/docs")
    raise HTTPException(status_code=404, detail="UI not found")


@app.get("/visualization/visualization.html", include_in_schema=False)
async def visualization_view():
    path = static_dir / "visualization.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="visualization view not found")
    return FileResponse(path)


@app.get(
    "/visualization/graph_data.json",
    include_in_schema=False,
    dependencies=[Depends(require_api_token)],
)
async def visualization_data():
    path = static_dir / "graph_data.json"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="graph_data.json not generated; run python main.py viz-export",
        )
    graphiti = await get_graphiti_dep()
    latest = await last_erasure_at(graphiti)
    if latest is not None and path.stat().st_mtime < latest.timestamp():
        raise HTTPException(status_code=409, detail="graph export predates an erasure; export it again")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.get("/health", tags=["System"])
async def health_check():
    try:
        graphiti = await get_graphiti_dep()
        result = await graphiti.driver.execute_query("RETURN 1 AS ok")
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
        logger.warning("Health check failed: %s", type(exc).__name__)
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
    if len(model) > 128 or any(unicodedata.category(c) == "Cc" for c in model):
        raise HTTPException(status_code=503, detail="transcription model misconfigured")
    try:
        # Bounded: a hung provider must not hold the request (and the
        # 25 MB buffer) forever.
        response = await asyncio.wait_for(
            client.audio.transcriptions.create(
                model=model,
                file=audio,
                language="ru",
            ),
            timeout=120.0,
        )
        return {"text": getattr(response, "text", None) or ""}
    except TimeoutError as exc:
        logger.error("Transcription timed out")
        raise HTTPException(status_code=504, detail="transcription provider timed out") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("Transcription failed: %s", type(exc).__name__)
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

    logger.info(
        "Chat completed",
        extra={"request_id": request_id, "user_id": user_id, "duration_ms": total_ms},
    )
    evidence_text = ""
    if context_result is not None and context_result.receipt is not None \
            and context_result.receipt.status == "OK":
        evidence_text = context_result.text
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
    return (os.getenv("ADAPTIVE_ANSWER_CHAT") or "1").strip().lower() not in {
        "0", "false", "off", "no",
    }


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
        logger.error("Adaptive answer routing failed (%s); plain reply served", type(exc).__name__)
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
        logger.error("Adaptive answer routing failed (%s); plain reply served", type(exc).__name__)
        return None
    if envelope.status is AnswerStatus.PROVISIONAL:
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # sync callers/tests: poll sweep still expires it
            logger.warning("No event loop; provisional expiry relies on poll sweep")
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
                    logger.error("Background spawn %s failed: %s", name, type(exc).__name__)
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
    if any(unicodedata.category(c) == "Cc" for c in source_description):
        raise HTTPException(status_code=400, detail="source_description must be single-line")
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
            completeness="unknown", error=type(exc).__name__,
        )
        logger.error("Upload spawn %s failed: %s", job_id, type(exc).__name__)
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
    if not q.strip() or len(q) > 10_000 or (group_id is not None and len(group_id) > 256):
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
    if (task_type is not None and len(task_type) > 256) or (
        context_hash is not None and len(context_hash) > 256
    ):
        raise HTTPException(status_code=400, detail="query parameter too large")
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
    if (task_type is not None and len(task_type) > 256) or (
        context_hash is not None and len(context_hash) > 256
    ):
        raise HTTPException(status_code=400, detail="query parameter too large")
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
    if not entity_name.strip() or len(entity_name) > 256:
        raise HTTPException(status_code=400, detail="entity_name too large or blank")
    graphiti = await get_graphiti_dep()
    result = await graphiti.driver.execute_query(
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
