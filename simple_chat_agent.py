"""Memory-aware chat agent.

The agent has one response path. Conversation persistence is best-effort and
runs through the shared background-task registry; summaries are built only from
persisted chat_turn episodes with real UUIDs.
"""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import logging
import uuid
from datetime import datetime, timezone
from time import perf_counter
from typing import TYPE_CHECKING, Optional, Tuple

import unicodedata

import openai
from graphiti_core.llm_client.errors import RateLimitError as GraphitiRateLimitError

from experience.redaction import redact_text

from core import persist_outcomes
from core.adaptive_answer import Route, route_plan
from core.chat_persistence import allocate_turn_index, fetch_persisted_turn_window, finalize_chat_episode
from core.config import get_config
from core.context_guard import build_context_receipt, degraded_context, recall_guard_fields
from core.conversation_buffer import clear_user_buffer, get_user_conversation_buffer
from core.driver_bounds import bounded_await
from core.erasure_guard import (
    ErasureFenceChanged, live_previous_episode_uuids, read_erasure_state, require_erasure_state,
    require_group_writable, quarantine_unconfirmed_episode,
)
from core.graphiti_client import get_write_semaphore
from core.late_writes import (
    begin_chat_write_attempt, finish_chat_attempts, record_chat_attempt_episode,
)
from core.graphrag_policy import plan_retrieval
from core.llm import llm_chat_response
from core.memory_lifecycle import should_recall
from core.memory_ops import MemoryOps
from core.prompt_boundary import MEMORY_DATA_POLICY, SUMMARY_DATA_POLICY, build_memory_user_content, build_summary_user_content
from core.provenance import build_provenance_record
from core.task_registry import spawn
from core.text_utils import chat_user_segment, is_correction_text, MC_VIRAMA_GLYPHS, safe_type_name

if TYPE_CHECKING:
    from core.types import ContextReceipt, ContextResult

logger = logging.getLogger(__name__)

def _real_isinstance(value, types) -> bool:
    # isinstance() consults a hostile __class__ property: one raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
    # with its secret at every site below (_clean_episode_uuid,
    # _document_outcome, _episode_uuid, answer_core, summary turns;
    # 2026-12-17 probe 27/27), and a __class__=str/dict/list/int spoof
    # crashed the base-class reads that followed. Classify by the real
    # type only; honest subclasses still pass and are read via the base
    # class at each site. Same mirror as core/memory_ops.
    return issubclass(type(value), types)


def _plain_str(value) -> str:
    # Rebuild a real str subclass without its __iter__/strip hooks, so a
    # lying subclass cannot attest text nobody sent/shown.
    return value if type(value) is str else str.__getitem__(value, slice(None))



def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 10/10 on the persist-
    # outcome sites, 13 raw sites) escaped verbatim with its message --
    # crashing the persist pipeline after the outcome was recorded,
    # masking the erasure-fence/core-error fallbacks, and losing a
    # completed answer/summary at its final info log. Same guard as
    # core.embeddings/core.memory_ops/api.jobs. The logger call itself
    # is sync with no await point, so no genuine cancellation is
    # swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass


class ChatWriteOutcomeUnknown(RuntimeError):
    """add_episode may have stored the episode; never repeat it automatically.

    A rate-limit error can surface after Graphiti stored the episode and its
    derived objects, so a retry could duplicate the turn in memory (and a
    repeat is not independent evidence).  Same rule as ingest's
    AmbiguousGraphitiWrite: report the outcome as unknown, keep the durable
    attempt record open, and let settlement decide with evidence.
    """

_CHAT_ATTEMPTS: contextvars.ContextVar = contextvars.ContextVar("fractal_chat_write_attempts", default=None)

SYSTEM_PROMPT = f"""Ты — Velan: ИИ-компаньон.

Принципы общения:
- Отвечай по-русски, кратко и по делу.
- Будь честным: не выдумывай факты и не соглашайся без оснований.
- Используй предоставленный блок памяти как источник контекста, а не как безусловную истину.
- {MEMORY_DATA_POLICY}
- При противоречиях предпочитай более свежие и явно помеченные обновления.
- Если данных не хватает, скажи об этом прямо.
- Для вопросов о собственной архитектуре опирайся на Architecture Manifest из project-memory, если он присутствует в контексте.
"""


# Write outcome statuses: a failed save must never look like "nothing happened".
PERSIST_PERSISTED = "persisted"   # episode + metadata written
PERSIST_PARTIAL = "partial"       # turn UUID known but pipeline incomplete, or partial document
PERSIST_FAILED = "failed"         # failure before turn write attempt, or failed document outcome
PERSIST_UNKNOWN = "unknown"       # outcome not established (e.g. lost reply or missing summary)
PERSIST_UNCONFIRMED = "unconfirmed"  # unresolved claim/identity/write or changed erasure fence


# Glyphs that render as blank (or nothing) yet are not whitespace and not
# Cc/Cf: braille blank, Hangul/Khmer fillers, CGJ, object replacement.
# "uuid"+blank rendered as the honest uuid while minting a parallel episode
# identity replayed into finalize/quarantine; invisible-only text attested
# a phantom turn/reply/summary/warning.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159"
)

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))



# Mc viramas / musical stems render as nothing on a Latin/Cyrillic base
# yet are category Mc, so a virama suffix minted a twin episode uuid.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    return ch in _BLANK_GLYPHS or ch in _FORMAT_MN or ch in _MC_VIRAMAS or unicodedata.category(ch) in (
        "Cc", "Cf", "Cs", "Co", "Cn", "Me")


def _has_visible(text: str) -> bool:
    """True iff some character actually renders (letter/number/symbol/
    punctuation base; emoji kept, blank glyphs and combining-only excluded)."""
    return any(
        ch not in _BLANK_GLYPHS and unicodedata.category(ch)[0] in "LNSP"
        for ch in text
    )


def _inert_text(value: str, *, cap: int = 500) -> str:
    """One-line, log-safe rendering: no control/bidi/surrogate characters,
    secrets redacted, whitespace collapsed, length capped.  Persist outcomes
    are shown to operators and stored in a registry, so an exception message
    must not forge log lines or carry a provider secret into either."""
    cleaned = "".join(
        " " if _is_invisible(ch) else ch
        for ch in value
    )
    rendered = " ".join(redact_text(cleaned).split())[:cap]
    return rendered if _has_visible(rendered) else ""


def _clean_episode_uuid(value) -> str | None:
    """Only a real, inert identifier string counts as a stored episode.

    Coercing 123/True/['a'] or accepting a newline-bearing string would let a
    malformed Graphiti reply forge the identity of a persisted turn (and be
    replayed into finalize/quarantine calls).  Anything else is honestly
    "no UUID", which the pipeline already reports as unknown/partial.
    """
    if not _real_isinstance(value, str):
        return None
    cleaned = str.strip(_plain_str(value))
    if not cleaned or len(cleaned) > 256:
        return None
    if any(_is_invisible(ch) or ch.isspace()
           or unicodedata.category(ch) == "Zs"
           or "\ufe00" <= ch <= "\ufe0f" for ch in cleaned):
        return None
    # Fullwidth/compatibility spellings render as a different identity than
    # they compare as; an identifier must be NFKC-stable with a visible base.
    # A uuid is identity, not prose: "..."/"$" alone must not attest
    # one (identity base L/N/So), though they stay visible as a reply.
    if unicodedata.normalize("NFKC", cleaned) != cleaned or not any(
        ch not in _BLANK_GLYPHS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in cleaned
    ):
        return None
    return cleaned


def _outcome(status: str, episode_uuid, exc) -> dict:
    return {"status": status, "episode_uuid": _clean_episode_uuid(episode_uuid),
            "error": None if exc is None else _inert_text(f"{safe_type_name(exc)}: {exc}")}


_DOC_COUNTERS = ("chunks", "added", "skipped_existing", "skipped_claim_held", "unconfirmed_existing", "unconfirmed_writes", "failed_chunks", "degraded_chunks")


def _document_outcome(result) -> dict:
    """Map ingest_text_document's summary to a persist status without overstating it."""
    if not _real_isinstance(result, dict):
        return {**_outcome(PERSIST_UNKNOWN, None, None), "error": "ingest returned no summary"}
    # Base-class reads: a dict subclass get()/__getitem__ can attest
    # counters/completeness that were never stored.
    completeness = dict.get(result, "completeness")
    # Only an exact str may classify: a hostile stored value's
    # __hash__/__eq__ in the lookup/comparison below is caller code
    # escaping with its message, and attests nothing anyway.
    if type(completeness) is not str:
        completeness = None
    result_status = dict.get(result, "status")
    if completeness is None:  # legacy summary cannot confirm persistence
        status = PERSIST_FAILED if type(result_status) is str and result_status == "error" else PERSIST_UNKNOWN
    else:
        status = {"complete": PERSIST_PERSISTED, "partial": PERSIST_PARTIAL, "failed": PERSIST_FAILED,
                  "unconfirmed": PERSIST_UNCONFIRMED}.get(
            completeness, PERSIST_UNKNOWN)
    counters = {}
    for k in _DOC_COUNTERS:
        raw = dict.get(result, k)
        # Rebuild plain int: a lying int subclass >= / arithmetic could
        # widen counters into a "complete" attestation nobody earned.
        if _real_isinstance(raw, int) and type(raw) is not bool:
            plain = int.__int__(raw)
            if plain >= 0:
                counters[k] = plain
    # A claimed "complete" is not evidence: recompute it from the counters
    # (same rule as knowledge.ingest._completeness).  complete beside
    # failed/degraded/unconfirmed chunks, zero chunks, missing counters or
    # impossible counts (added > chunks) must not attest persisted.
    chunks_total = counters.get("chunks")
    if chunks_total is not None and any(
            v > chunks_total for k, v in counters.items() if k != "chunks"):
        status = PERSIST_UNKNOWN
    elif status == PERSIST_PERSISTED:
        if (type(result_status) is str and result_status == "error") or len(counters) != len(_DOC_COUNTERS):
            status = PERSIST_UNKNOWN
        else:
            confirmed = counters["added"] + counters["skipped_existing"]
            uncertain = (counters["skipped_claim_held"]
                         + counters["unconfirmed_existing"]
                         + counters["unconfirmed_writes"])
            bad = counters["failed_chunks"] + counters["degraded_chunks"]
            if chunks_total == 0 or confirmed != chunks_total or bad or uncertain:
                if uncertain and not bad:
                    status = PERSIST_UNCONFIRMED
                elif confirmed == 0 and not uncertain:
                    status = PERSIST_FAILED
                else:
                    status = PERSIST_PARTIAL
    outcome = _outcome(status, None, None)
    warnings = dict.get(result, "warnings")
    if status != PERSIST_PERSISTED and _real_isinstance(warnings, (list, tuple)):
        # Base-class iteration: a list subclass __iter__ invents warnings.
        stored = (list.__iter__(warnings) if _real_isinstance(warnings, list)
                  else tuple.__iter__(warnings))
        rendered = [t for w in stored if _real_isinstance(w, str)
                    for t in [_inert_text(_plain_str(w))] if t]
        if rendered:
            outcome["error"] = "; ".join(rendered)[:500]
    # Counters are evidence about what was stored: only real non-negative
    # ints survive; bool/nan/str garbage is dropped, never reported as fact.
    outcome["chunks"] = counters
    return outcome


def _episode_uuid(result) -> str | None:
    # episode/uuid properties are caller code: a forged BaseException
    # with a secret message must not escape a sync classification
    # surface; unreadable attests no uuid.
    try:
        episode = getattr(result, "episode", result)
        if _real_isinstance(episode, dict):
            return _clean_episode_uuid(dict.get(episode, "uuid"))
        return _clean_episode_uuid(getattr(episode, "uuid", None))
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        return None


class SimpleChatAgent:
    def __init__(self, llm_client, memory: MemoryOps):
        self.last_persist_id: str | None = None
        self.llm_client = llm_client
        self.memory = memory

    async def answer(self, user_message: str) -> str:
        reply, _, _ = await self.answer_core(user_message)
        return reply

    async def answer_core(
        self, user_message: str, *, route: Route | None = None
    ) -> Tuple[str, str, Optional["ContextResult"]]:
        # A non-string or blank turn is caller noise, not a conversation:
        # no recall, no provider call, no buffer entry, no persistence.
        # (The HTTP boundary already rejects these; the agent must not rely
        # on every caller remembering to.)
        if not _real_isinstance(user_message, str) or not _has_visible(_plain_str(user_message)):
            fallback = "Пустое сообщение. Напишите, пожалуйста, текст запроса."
            return fallback, f"User: [empty]\nAssistant: {fallback}", None
        # Lone surrogates (broken decode upstream) would make the stored
        # turn and its hash un-encodable as UTF-8; normalize once here so
        # prompt, buffer, persistence and summary all see the same text.
        user_message = "".join(
            "\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch
            for ch in _plain_str(user_message)
        )
        # route=None keeps the legacy call exactly (old fakes/callers);
        # a route changes recall budget/context/effort before any work.
        adaptive_plan = route_plan(route) if route is not None else None
        from core.types import ContextResult
        config = get_config()
        started = perf_counter()
        try:
            # Read before using RAM, recall, or scheduling any write. If the DB
            # fence is unavailable, no previous conversation is sent to a model.
            expected_state = await read_erasure_state(self.memory.graphiti)
            if len(user_message) > config.app.max_chat_turn_chars:
                return await self._handle_long_message(user_message, expected_state=expected_state)
            conversation_buffer = get_user_conversation_buffer(
                self.memory.user_id, erasure_state=expected_state)
            conversation_id = conversation_buffer.conversation_id
            recall_enabled, recall_reason = should_recall(user_message, config.memory.recall_mode)
            if adaptive_plan is not None and adaptive_plan.force_recall and not recall_enabled \
                    and config.memory.recall_mode != "off":
                # Deep-first earns its label; explicit owner "off" still wins.
                recall_enabled, recall_reason = True, f"deep-first route forces recall ({recall_reason})"
            recall_timeout = (
                adaptive_plan.recall_timeout(config.memory.recall_timeout_seconds)
                if adaptive_plan is not None else config.memory.recall_timeout_seconds
            )
            context_tokens = (
                min(adaptive_plan.context_tokens, config.app.max_context_tokens)
                if adaptive_plan is not None else 2000
            )
            context_result: ContextResult

            if recall_enabled:
                try:
                    # bounded_await, not wait_for (2026-12-16 probe):
                    # recall swallowing CancelledError attested forged
                    # memory as OK after the budget and a looping one
                    # held the turn past it; a driver TimeoutError /
                    # self-cancel masqueraded as budget expiry / outer
                    # cancel. bounded_await's TimeoutError is only real
                    # expiry (DEGRADED_TIMEOUT); driver failure is
                    # RuntimeError (honest DEGRADED_ERROR); outer
                    # cancellation propagates, never degraded.
                    context_result = await bounded_await(
                        self.memory.build_context_for_query(
                            user_message,
                            scopes=["personal", "project", "knowledge", "experience"],
                            max_tokens=context_tokens,
                            include_episodes=True,
                            include_entities=True,
                            # Same budget inside recall: a slow scope degrades
                            # to partial memory instead of the outer bound
                            # cancelling scopes that already answered.
                            timeout_seconds=recall_timeout,
                        ),
                        recall_timeout,
                    )
                    retrieval_plan = plan_retrieval(user_message, "auto")
                    context_result.receipt = build_context_receipt(
                        query=user_message,
                        context=context_result,
                        requested_mode=retrieval_plan.requested_mode.value,
                        effective_mode=retrieval_plan.effective_mode.value,
                        reason=retrieval_plan.reason,
                        status="OK",
                        max_tokens=context_tokens,
                    )
                except (TimeoutError, asyncio.TimeoutError):
                    context_result = degraded_context(
                        query=user_message,
                        status="DEGRADED_TIMEOUT",
                        reason=f"recall exceeded {recall_timeout:.3f}s",
                        max_tokens=context_tokens,
                    )
                    _safe_log("warning",
                        "Memory recall timed out; continuing without memory",
                        extra={"user_id": self.memory.user_id, "conversation_id": conversation_id},
                    )
                except Exception as exc:  # recall failure must not block reply
                    context_result = degraded_context(
                        query=user_message,
                        status="DEGRADED_ERROR",
                        reason=safe_type_name(exc),
                        max_tokens=context_tokens,
                    )
                    _safe_log("warning",
                        "Memory recall failed; continuing without memory: %s",
                        safe_type_name(exc),
                        extra={"user_id": self.memory.user_id, "conversation_id": conversation_id},
                    )

                user_content = build_memory_user_content(user_message, context_result.text)
            else:
                context_result = degraded_context(
                    query=user_message,
                    status="SKIPPED",
                    reason=recall_reason,
                    max_tokens=2000,
                )
                user_content = build_memory_user_content(user_message)

            _safe_log("debug",
                "Memory recall decision",
                extra={
                    "user_id": self.memory.user_id,
                    "conversation_id": conversation_id,
                    "recall_mode": config.memory.recall_mode,
                    "recall_enabled": recall_enabled,
                    "recall_reason": recall_reason,
                    "context_status": context_result.receipt.status if context_result.receipt else "UNKNOWN",
                },
            )
            await require_erasure_state(self.memory.graphiti, expected_state)
            if get_user_conversation_buffer(self.memory.user_id, erasure_state=expected_state) is not conversation_buffer:
                raise ErasureFenceChanged("conversation buffer was cleared")
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            # Bounded replay: 6 messages could be 72k chars of history alone,
            # dwarfing the recall context and slowing every fast answer.
            messages.extend(conversation_buffer.get_recent_messages(6, max_chars=12_000))
            messages.append({"role": "user", "content": user_content})
            llm_kwargs = (
                {
                    "reasoning_effort": adaptive_plan.reasoning_effort,
                    "timeout_seconds": adaptive_plan.llm_timeout_seconds,
                }
                if adaptive_plan is not None else {}
            )
            response = "".join(
                "\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch
                for ch in await llm_chat_response(
                    messages, context="chat", client=self.llm_client, **llm_kwargs
                )
            ).strip()
            if not _has_visible(response):
                raise RuntimeError("LLM returned an empty response")
            # A provider call already in flight cannot be recalled. Its output
            # must not reach the client, RAM or a persistence task after a fence change.
            await require_erasure_state(self.memory.graphiti, expected_state)
            if get_user_conversation_buffer(self.memory.user_id, erasure_state=expected_state) is not conversation_buffer:
                raise ErasureFenceChanged("conversation buffer was cleared")
            conversation_text = f"User: {user_message}\nAssistant: {response}"
            conversation_buffer.add_turn(user_message, response)
            persist_id = persist_outcomes.new_persist_id("chat")
            persist_outcomes.mark_pending(persist_id, user_id=self.memory.user_id)
            self.last_persist_id = persist_id
            spawn(
                self._persist_turn_pipeline(
                    conversation_id=conversation_id,
                    conversation_text=conversation_text,
                    context_receipt=context_result.receipt,
                    persist_id=persist_id,
                    expected_state=expected_state,
                ),
                name=f"chat-persist:{self.memory.user_id}:{conversation_id}",
            )
            _safe_log("info",
                "Chat answer completed",
                extra={
                    "user_id": self.memory.user_id,
                    "conversation_id": conversation_id,
                    "duration_ms": (perf_counter() - started) * 1000,
                    "memory_recall": recall_enabled,
                    "context_status": context_result.receipt.status if context_result.receipt else "UNKNOWN",
                },
            )
            return response, conversation_text, context_result
        except ErasureFenceChanged:
            clear_user_buffer(self.memory.user_id)
            _safe_log("warning", "Chat discarded after erasure fence changed")
            fallback = "Память изменилась во время обработки. Повторите запрос."
            return fallback, f"User: {user_message}\nAssistant: {fallback}", None
        except Exception as exc:
            _safe_log("error", "Chat agent core error: %s", safe_type_name(exc))
            fallback = "Извините, произошла ошибка при обработке запроса. Попробуйте ещё раз."
            return fallback, f"User: {user_message}\nAssistant: {fallback}", None

    async def _persist_turn_pipeline(
        self,
        *,
        conversation_id: str,
        conversation_text: str,
        expected_state: tuple[int, bool],
        context_receipt: "ContextReceipt | None" = None,
        persist_id: str | None = None,
    ) -> dict:
        graphiti = self.memory.graphiti
        persist_id = persist_id or persist_outcomes.new_persist_id("chat")
        turn_uuid = None
        episode_write_started = False
        attempts: list[dict] = []
        _CHAT_ATTEMPTS.set(attempts)      # task-local: _persist_episode records its write attempts here
        try:
            await require_erasure_state(graphiti, expected_state)
            turn_index = await allocate_turn_index(graphiti, self.memory.user_id, conversation_id)
            await require_erasure_state(graphiti, expected_state)
            episode_write_started = True
            turn_uuid = await self._persist_episode(name="chat_turn", body=conversation_text,
                                                    op_name="add_episode:chat", expected_state=expected_state)
            await finalize_chat_episode(
                graphiti, episode_uuid=turn_uuid, user_id=self.memory.user_id,
                group_id=get_config().memory.personal_group_id, expected_state=expected_state,
                metadata={"conversation_id": conversation_id, "turn_index": turn_index,
                          "episode_kind": "chat_turn",
                          "is_correction": bool(chat_user_segment(conversation_text))
                          and is_correction_text(chat_user_segment(conversation_text)),
                          "summarized": False, **recall_guard_fields(context_receipt)},
            )
            # A summary is admitted only if every source turn is still visible (finalize checks
            # each one); an erasure elsewhere does not stop summaries.
            if turn_index % 10 == 0:
                await self._create_persisted_summary(conversation_id=conversation_id, end_turn_index=turn_index,
                                                     expected_state=expected_state)
            await require_erasure_state(graphiti, expected_state)
            outcome = _outcome(PERSIST_PERSISTED, turn_uuid, None)
            await finish_chat_attempts(graphiti, attempts, completed=True)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            await asyncio.shield(finish_chat_attempts(graphiti, attempts, completed=False))
            # Before the episode write started nothing was sent -> failed (not unknown).
            if turn_uuid:
                status = PERSIST_PARTIAL
            elif episode_write_started:
                status = PERSIST_UNKNOWN
            else:
                status = PERSIST_FAILED
            outcome = _outcome(status, turn_uuid, exc)
            self._record_persist_outcome(persist_id, outcome, conversation_id)
            if _real_isinstance(exc, asyncio.CancelledError):
                raise
            return outcome
        except ErasureFenceChanged as exc:
            if turn_uuid:
                try:
                    await quarantine_unconfirmed_episode(graphiti, turn_uuid)
                except Exception:
                    _safe_log("error", "Could not mark stale chat episode; global quarantine remains")
            await finish_chat_attempts(graphiti, attempts, completed=False)
            outcome = _outcome(PERSIST_UNCONFIRMED if episode_write_started else PERSIST_FAILED, turn_uuid, exc)
        except Exception as exc:
            await finish_chat_attempts(graphiti, attempts, completed=False)
            outcome = _outcome(PERSIST_PARTIAL if turn_uuid else
                               PERSIST_UNKNOWN if episode_write_started else PERSIST_FAILED, turn_uuid, exc)
        self._record_persist_outcome(persist_id, outcome, conversation_id)
        return outcome

    def _record_persist_outcome(self, persist_id: str, outcome: dict, conversation_id: str | None = None) -> None:
        """Single place that publishes a write outcome (registry + log level by status)."""
        persist_outcomes.record(persist_id, outcome, user_id=self.memory.user_id)
        extra = {"conversation_id": conversation_id, "user_id": self.memory.user_id,
                 "persist_id": persist_id, "persist_status": outcome["status"]}
        if outcome["status"] == PERSIST_PERSISTED:
            _safe_log("info", "Persistence outcome persisted", extra=extra)
        else:
            _safe_log("error", "Persistence outcome %s: %s", outcome["status"], outcome.get("error"), extra=extra)

    async def _persist_episode(self, *, name: str, body: str, op_name: str,
                               expected_state: tuple[int, bool]) -> str:
        graphiti = self.memory.graphiti
        request_id = str(uuid.uuid4())[:8]
        semaphore = get_write_semaphore()
        attempts = _CHAT_ATTEMPTS.get()
        mine: dict = {}
        async def write():
            async with semaphore:
                await require_erasure_state(graphiti, expected_state)
                group = get_config().memory.personal_group_id
                await require_group_writable(graphiti, group)
                now = datetime.now(timezone.utc)
                previous = await live_previous_episode_uuids(graphiti, group, now)
                if attempts is not None and not mine:
                    # Durable record BEFORE the call (once per episode, not per rate-limit retry): if the
                    # reply is lost, this record is what keeps the group paused across an erasure.
                    mine.update(id=await begin_chat_write_attempt(
                        graphiti, group_id=group, expected_revision=expected_state[0],
                        persist_id=request_id,
                        body_sha256=hashlib.sha256(body.encode('utf-8')).hexdigest()), group=group, revision=expected_state[0], uuid=None)
                    attempts.append(mine)
                try:
                    return await graphiti.add_episode(
                        name=name, episode_body=body, source_description="chat", reference_time=now, group_id=group,
                        **({} if previous is None else {"previous_episode_uuids": previous}))
                except (openai.RateLimitError, GraphitiRateLimitError) as exc:
                    raise ChatWriteOutcomeUnknown(
                        f"{op_name}: rate limit from add_episode; write outcome unknown, not retried"
                    ) from exc
        # No rate-limit retry here (unlike repeat-safe embedding calls): see
        # ChatWriteOutcomeUnknown.  This also removes up to ~240s of default
        # backoff sleep (or an unbounded provider hint) from background
        # persistence, so the next turn's memory state settles promptly.
        result = await write()
        episode_uuid = _episode_uuid(result)
        if not episode_uuid:
            raise RuntimeError(f"{op_name} returned no episode UUID")
        if mine:
            mine["uuid"] = episode_uuid
            await record_chat_attempt_episode(graphiti, mine["id"], episode_uuid)
        # Raw upstream result is not yet a finalized chat artifact.
        return episode_uuid

    async def _create_persisted_summary(self, *, conversation_id: str, end_turn_index: int,
                                         expected_state: tuple[int, bool]) -> None:
        graphiti = self.memory.graphiti
        await require_erasure_state(graphiti, expected_state)
        turns = await fetch_persisted_turn_window(
            graphiti, user_id=self.memory.user_id, conversation_id=conversation_id,
            end_turn_index=end_turn_index, window_size=10, wait_timeout=25.0,
            expected_revision=expected_state[0],
        )
        if len(turns) != 10 or [turn.get("turn_index") for turn in turns] != list(range(end_turn_index - 9, end_turn_index + 1)) or len({turn.get("uuid") for turn in turns}) != 10:
            _safe_log("warning", "Skipping chat summary because persisted window is incomplete")
            return
        await require_erasure_state(graphiti, expected_state)
        summary_text = await _generate_chat_summary(turns)
        await require_erasure_state(graphiti, expected_state)
        summary_uuid = await self._persist_episode(name="chat_summary", body=summary_text,
                                                    op_name="add_episode:summary", expected_state=expected_state)
        source_uuids = [str(turn["uuid"]) for turn in turns]
        start_turn_index = int(turns[0]["turn_index"])
        provenance = build_provenance_record(kind="chat_summary", source_ids=source_uuids,
                                             activity="chat_summary_synthesis", agent="fractal:summary", payload=summary_text)
        try:
            await finalize_chat_episode(
                graphiti, episode_uuid=summary_uuid, user_id=self.memory.user_id,
                group_id=get_config().memory.personal_group_id, expected_state=expected_state,
                metadata={"conversation_id": conversation_id, "episode_kind": "chat_summary",
                          "covers_turns": f"{start_turn_index}-{end_turn_index}",
                          "summarized_turns": source_uuids, "derived_source_ids": source_uuids,
                          "provenance_id": provenance["provenance_id"], "provenance_activity": provenance["activity"],
                          "provenance_agent": provenance["agent"], "payload_sha256": provenance["payload_sha256"]},
            )
            await require_erasure_state(graphiti, expected_state)
        except Exception:
            try:
                await quarantine_unconfirmed_episode(graphiti, summary_uuid)
            except Exception:
                _safe_log("error", "Could not mark unconfirmed summary")
            raise
        _safe_log("info", "Chat summary created", extra={"summary_uuid": summary_uuid, "conversation_id": conversation_id})

    async def _handle_long_message(self, text: str, *, expected_state: tuple[int, bool] | None = None):
        from core.types import ContextResult
        from knowledge.ingest import ingest_text_document
        if expected_state is None:
            expected_state = await read_erasure_state(self.memory.graphiti)
        await require_erasure_state(self.memory.graphiti, expected_state)
        buffer = get_user_conversation_buffer(self.memory.user_id, erasure_state=expected_state)
        response = "Большой текст поставлен в очередь на сохранение. Подтверждение записи ещё не получено."
        doc_persist_id = persist_outcomes.new_persist_id("document")
        persist_outcomes.mark_pending(doc_persist_id, user_id=self.memory.user_id)
        self.last_persist_id = doc_persist_id
        async def store_document():
            try:
                await require_erasure_state(self.memory.graphiti, expected_state)
                result = await ingest_text_document(self.memory.graphiti, text, source_description="chat_document",
                                                    user_id=self.memory.user_id, group_id=get_config().memory.personal_group_id,
                                                    expected_revision=expected_state[0])
                await require_erasure_state(self.memory.graphiti, expected_state)
                outcome = _document_outcome(result)
            except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
                self._record_persist_outcome(doc_persist_id, _outcome(PERSIST_UNKNOWN, None, exc))
                if _real_isinstance(exc, asyncio.CancelledError):
                    raise
                return
            except ErasureFenceChanged as exc:
                outcome = _outcome(PERSIST_UNCONFIRMED, None, exc)
            except Exception as exc:
                _safe_log("error", "Long chat document persistence failed: %s", safe_type_name(exc))
                outcome = _outcome(PERSIST_FAILED, None, exc)
            self._record_persist_outcome(doc_persist_id, outcome)
        spawn(store_document(), name=f"chat-document:{self.memory.user_id}")
        buffer.add_turn(f"[LONG TEXT DOCUMENT: {len(text)} chars]", response)
        empty_context = ContextResult(text="", token_estimate=0, sources={})
        return response, f"User: [Long Text]\nAssistant: {response}", empty_context


async def _generate_chat_summary(turns: list[dict]) -> str:
    if not _real_isinstance(turns, (list, tuple)) or not (
            list.__len__(turns) if _real_isinstance(turns, list)
            else tuple.__len__(turns)):
        raise ValueError("summary needs a non-empty list of persisted turns")
    # Base-class slice/reads: subclass __getitem__/get/__iter__ invent
    # turns or text that were never persisted.
    stored = (list.__getitem__(turns, slice(0, 50))
              if _real_isinstance(turns, list)
              else tuple.__getitem__(turns, slice(0, 50)))
    parts = []
    for turn in stored:
        if not _real_isinstance(turn, dict):
            continue
        content = dict.get(turn, "content")
        if _real_isinstance(content, str):
            plain = _plain_str(content)
            if _has_visible(plain):
                parts.append(plain[:20_000])
    if not parts:
        raise ValueError("summary turns carry no text")
    conversation_text = "\n".join(parts)[:100_000]
    prompt = build_summary_user_content(conversation_text)
    messages = [
        {"role": "system", "content": SUMMARY_DATA_POLICY},
        {"role": "user", "content": prompt},
    ]
    response = (await llm_chat_response(messages, context="summary")).strip()
    if not _has_visible(response):
        raise RuntimeError("summary LLM returned an empty response")
    return response
