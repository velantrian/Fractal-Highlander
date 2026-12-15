"""Central model policy for Fractal Memory.

Keep active runtime defaults in one place. Historical model references belong in
docs/AI_MODEL_EVOLUTION.md and must not silently become runtime defaults again.
"""

import unicodedata

from core.text_utils import is_mixed_script_identifier

MODEL_POLICY_AS_OF = "2026-08-24"

_MAX_CONTEXT_CHARS = 64
_MAX_MODEL_CHARS = 256


def _reject_dirty(value: str, field: str, max_chars: int) -> None:
    if len(value) > max_chars:
        raise ValueError(f"{field} exceeds {max_chars} characters")
    # Bidi/zero-width/surrogate look-alikes ("summary\u200b",
    # "gpt-5\u202e") must not silently reroute to the expensive chat
    # model or lose reasoning-model handling. A Cyrillic homoglyph
    # ("summ\u0430ry") did exactly that reroute silently, and a
    # non-ASCII dash ("gpt\u20115.6") silently lost reasoning handling;
    # both are refused loudly instead of misrouted quietly.
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
           or (unicodedata.category(ch) == "Pd" and ch != "-")
           for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    if is_mixed_script_identifier(value):
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")

# Current OpenAI runtime defaults.
# Terra balances capability and cost for interactive + extraction workloads.
# Luna is the lower-cost model for summaries and Graphiti's smaller prompts.
DEFAULT_CHAT_MODEL = "gpt-5.6-terra"
DEFAULT_SUMMARY_MODEL = "gpt-5.6-luna"
DEFAULT_GRAPHITI_MODEL = "gpt-5.6-terra"
DEFAULT_GRAPHITI_SMALL_MODEL = "gpt-5.6-luna"
DEFAULT_OPENAI_REASONING_EFFORT = "none"

# Kept stable because this remains a current OpenAI embedding family and changing
# embedding dimensions/model identity would require an explicit reindex decision.
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def default_model_for_context(context: str | None) -> str:
    """Resolve the built-in model default for a local LLM workload."""
    if context is not None and not isinstance(context, str):
        raise TypeError("context must be a string or None")
    if context:
        _reject_dirty(context, "context", _MAX_CONTEXT_CHARS)
    normalized = (context or "").strip().lower()
    if normalized in {"summary", "general"}:
        return DEFAULT_SUMMARY_MODEL
    return DEFAULT_CHAT_MODEL


# Family name must end at a boundary: "gpt-50"/"o10" are not the gpt-5/o1
# families, while a provider prefix ("openai/gpt-5.6-terra") still is.
_REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def is_reasoning_model(model: str) -> bool:
    """Return whether optional sampling params should be omitted for the model."""
    if model is not None and not isinstance(model, str):
        raise TypeError("model must be a string")
    if model:
        _reject_dirty(model, "model", _MAX_MODEL_CHARS)
    normalized = (model or "").strip().lower().rsplit("/", 1)[-1]
    for prefix in _REASONING_PREFIXES:
        if normalized == prefix or normalized.startswith((prefix + "-", prefix + ".")):
            return True
    return False
