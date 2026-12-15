import asyncio
import logging
import math
import os
import unicodedata

from openai import AsyncOpenAI

from core.model_policy import default_model_for_context, is_reasoning_model

logger = logging.getLogger(__name__)

_aclient = None

# A provider call with no deadline can hold a "fast" answer hostage for the
# SDK's own defaults (minutes per attempt, plus retries). Every call here
# gets an explicit budget; adaptive routes pass tighter/looser ones.
DEFAULT_TIMEOUT_SECONDS = 120.0
MAX_TIMEOUT_SECONDS = 600.0
# Summarisation input bound: consolidation must not turn into an unbounded
# prompt (cost + provider rejection) just because memory grew.
MAX_SUMMARIZE_CHARS = 60_000


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) \
            or not isinstance(timeout_seconds, (int, float)) \
            or not math.isfinite(timeout_seconds) \
            or not 0 < timeout_seconds <= MAX_TIMEOUT_SECONDS:
        raise ValueError(
            f"timeout_seconds must be finite and in (0, {MAX_TIMEOUT_SECONDS}], "
            f"got {timeout_seconds!r}"
        )
    return float(timeout_seconds)


def get_async_client():
    global _aclient
    if _aclient is None:
        api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if not api_key:
            logger.warning("OPENAI_API_KEY not set, LLM calls will fail.")
            return None
        _aclient = AsyncOpenAI(api_key=api_key)
    return _aclient


def _clean_model_name(value: str) -> str:
    """Env model names land in requests and log lines: no controls, bounded."""
    value = value.strip()
    if not value or len(value) > 128 or any(
            unicodedata.category(c) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
            for c in value):
        return ""
    return value


def _select_model_for_context(context: str | None) -> str:
    """Select an OpenAI model for the workload with explicit env overrides."""
    if context is not None and not isinstance(context, str):
        raise TypeError("context must be a string or None")
    ctx = (context or "").strip().upper()
    # Only a plain identifier may name an env override; anything else
    # (spaces, punctuation, huge strings) simply has no override.
    if ctx and len(ctx) <= 64 and all(c.isalnum() or c == "_" for c in ctx):
        value = _clean_model_name(os.getenv(f"{ctx}_OPENAI_MODEL") or "")
        if value:
            return value

    value = _clean_model_name(os.getenv("OPENAI_MODEL") or "")
    if value:
        return value

    return default_model_for_context(context)


def _first_choice_text(resp, *, what: str) -> str:
    choices = getattr(resp, "choices", None)
    if not isinstance(choices, (list, tuple)) or not choices:
        raise RuntimeError(f"LLM {what} provider returned no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if content is None:
        return ""
    if not isinstance(content, str):
        raise RuntimeError(f"LLM {what} provider returned malformed content")
    return content


async def llm_summarize(
    text_list: list[str],
    context: str = "general",
    *,
    client=None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Summarize facts into a bounded high-level abstraction.

    Failures raise, like llm_chat_response: an error string returned as a
    "summary" would be stored in memory as if it were consolidated fact.
    """
    timeout = _validate_timeout(timeout_seconds)
    if not isinstance(text_list, (list, tuple)) \
            or not all(isinstance(item, str) for item in text_list):
        raise TypeError("text_list must be a list of strings")
    items = [item for item in text_list if item.strip()]
    if not items:
        raise ValueError("text_list has no non-empty facts to summarize")

    if client is None:
        client = get_async_client()
    if not client:
        raise RuntimeError("LLM client unavailable")

    model = _select_model_for_context(context)
    # Build the bounded prompt incrementally: joining an unbounded list
    # first would allocate the very memory the cap exists to prevent.
    parts: list[str] = []
    total = 0
    for item in items[:10_000]:
        parts.append(item)
        total += len(item) + 3
        if total > MAX_SUMMARIZE_CHARS:
            break
    joined_text = "\n- ".join(parts)
    if len(joined_text) > MAX_SUMMARIZE_CHARS:
        joined_text = (
            joined_text[:MAX_SUMMARIZE_CHARS]
            + "\n- [truncated: input exceeded summarisation bound]"
        )
    prompt = (
        "You are a memory consolidation system for an AI agent.\n"
        f"Context: {context}\n\n"
        "Below is a list of recent episodic memories and facts:\n"
        f"- {joined_text}\n\n"
        "Task: Synthesize these details into 3-5 high-level abstract insights or patterns. "
        "Ignore trivial details. Focus on what changed, what was decided, or what was learned.\n"
        "Output format: Bullet points."
    )

    request = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    # GPT-5 family models reject legacy sampling parameters such as temperature.
    if not is_reasoning_model(model):
        request["temperature"] = 0.3
    try:
        resp = await asyncio.wait_for(
            client.chat.completions.create(**request), timeout=timeout
        )
    except (TimeoutError, asyncio.TimeoutError) as exc:
        logger.error("LLM summarize timed out after %.1fs (model %s)", timeout, model)
        raise RuntimeError("LLM summarize provider timed out") from exc
    except Exception as exc:  # noqa: BLE001
        # Provider errors can echo credentials; log the type, never the text.
        logger.error("LLM error with model %s: %s", model, type(exc).__name__)
        raise RuntimeError("LLM summarize provider failed") from exc
    return _first_choice_text(resp, what="summarize")


_REASONING_EFFORTS = {"none", "low", "medium", "high"}
_MESSAGE_ROLES = {"system", "user", "assistant", "tool", "developer"}
MAX_MESSAGES = 500
MAX_MESSAGES_CHARS = 1_000_000


def _validate_messages(messages) -> list[dict]:
    """A string/None/dirty-typed payload must fail here, not at the provider
    (or worse, be iterated character by character into a prompt)."""
    if not isinstance(messages, (list, tuple)) or not messages:
        raise TypeError("messages must be a non-empty list of dicts")
    if len(messages) > MAX_MESSAGES:
        raise ValueError(f"messages exceeds {MAX_MESSAGES} entries")
    total = 0
    cleaned = []
    for message in messages:
        if not isinstance(message, dict):
            raise TypeError("each message must be a dict")
        role, content = message.get("role"), message.get("content")
        if role not in _MESSAGE_ROLES or not isinstance(content, str):
            raise TypeError("each message needs a known role and string content")
        total += len(content)
        if total > MAX_MESSAGES_CHARS:
            raise ValueError("messages exceed total size bound")
        cleaned.append({"role": role, "content": content})
    return cleaned


async def llm_chat_response(
    messages: list[dict],
    context: str = "chat",
    client=None,
    reasoning_effort: str | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> str:
    """Generate a chat response using the configured current model policy.

    Provider failures are raised instead of being returned as normal assistant
    text. This prevents error strings from entering the conversation buffer or
    durable chat memory as if they were successful model responses.

    ``reasoning_effort`` (adaptive route) is sent only to reasoning
    models; for other models it is omitted rather than risking a
    provider rejection that would fail the whole reply.

    ``timeout_seconds`` bounds the whole provider call (adaptive route:
    fast answers get a tight budget, deep-first a looser one); a timeout
    raises instead of silently riding SDK retry defaults.
    """
    timeout = _validate_timeout(timeout_seconds)
    messages = _validate_messages(messages)
    if client is None:
        client = get_async_client()
    if not client:
        raise RuntimeError("LLM client unavailable")

    model = _select_model_for_context(context)
    request: dict = {"model": model, "messages": messages}
    if isinstance(reasoning_effort, str) and reasoning_effort in _REASONING_EFFORTS \
            and is_reasoning_model(model):
        request["reasoning_effort"] = reasoning_effort

    try:
        resp = await asyncio.wait_for(
            client.chat.completions.create(**request), timeout=timeout
        )
    except (TimeoutError, asyncio.TimeoutError) as exc:
        logger.error("LLM chat timed out after %.1fs (model %s)", timeout, model)
        raise RuntimeError("LLM chat provider timed out") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("LLM chat error with model %s: %s", model, type(exc).__name__)
        raise RuntimeError("LLM chat provider failed") from exc
    return _first_choice_text(resp, what="chat")
