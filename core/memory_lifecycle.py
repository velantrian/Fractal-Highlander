"""Bounded memory lifecycle policies inspired by external agent-memory systems.

This module is intentionally policy-only: scoring or consolidation planning never
writes to Graphiti/Neo4j. Persistence remains an explicit caller decision.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import asdict, dataclass
from enum import Enum
from itertools import islice
from types import MappingProxyType
from typing import Iterable

from core.text_utils import is_mixed_script_identifier


class RecallMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    ALWAYS = "always"


class OriginClass(str, Enum):
    OWNER = "owner"
    AGENT_DERIVED = "agent_derived"
    UNTRUSTED = "untrusted"
    SYSTEM = "system"


TRIVIAL_CHAT = frozenset({
    "привет", "здравствуй", "здравствуйте", "спасибо", "ок", "окей",
    "hello", "hi", "thanks", "thank you", "yes", "no",
})
MEMORY_MARKERS = (
    "помни", "помнишь", "раньше", "до этого", "мы обсуждали", "мой проект",
    "предыдущ", "решение", "история", "remember", "previous", "before",
    "we discussed", "my project", "decision", "history",
)
# Above this size a turn cannot be trivial, so AUTO recall is decided without
# lower-casing/splitting/joining a copy of the whole message (the marker scan
# only ever changed the explanation, never the decision, for such turns).
_LONG_QUERY_CHARS = 4096
MAX_CONSOLIDATION_CANDIDATES = 5000


_MAX_ENUM_CHARS = 64


def _coerce_enum(enum_cls, value, label: str):
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str) and len(value) <= _MAX_ENUM_CHARS:
        try:
            return enum_cls(value.strip().lower())
        except ValueError:
            pass
    # Never echo the rejected value: a 100k-char or newline-bearing
    # "origin_class" must not be copied verbatim into plans and logs.
    raise ValueError(f"invalid {label}")


def should_recall(query: str, mode: str | RecallMode = RecallMode.AUTO) -> tuple[bool, str]:
    """Return a conservative pre-reply retrieval decision with an explanation.

    AUTO skips only obviously trivial turns. Substantive or ambiguous queries
    still retrieve memory, preserving recall quality over token savings.
    """
    selected = _coerce_enum(RecallMode, mode, "recall mode")
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if selected is RecallMode.OFF:
        return False, "recall mode is off"
    if selected is RecallMode.ALWAYS:
        return True, "recall mode is always"
    if len(query) > _LONG_QUERY_CHARS:
        if not query.strip():
            return False, "empty query"
        return True, "conservative auto recall for substantive query"
    text = " ".join(query.strip().lower().split())
    if not text:
        return False, "empty query"
    if text in TRIVIAL_CHAT:
        return False, "trivial conversational turn"
    if any(marker in text for marker in MEMORY_MARKERS):
        return True, "explicit memory/history signal"
    if len(text) <= 12 and text.rstrip("!?.,") in TRIVIAL_CHAT:
        return False, "short trivial conversational turn"
    return True, "conservative auto recall for substantive query"


@dataclass(frozen=True)
class PromotionSignals:
    relevance: float = 0.0
    frequency: float = 0.0
    query_diversity: float = 0.0
    recency: float = 0.0
    consolidation: float = 0.0
    conceptual_richness: float = 0.0

    def normalized(self) -> "PromotionSignals":
        values = {}
        for key, value in asdict(self).items():
            # bool/str/None are not measurements, and a non-finite signal must
            # not silently become 0.0 (NaN) or a perfect 1.0 (inf).
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"signal {key} must be a finite number")
            try:
                number = float(value)
            except OverflowError:
                # A huge int (10**400) is not a measurement; OverflowError
                # must not sink explain_promotion or a whole plan.
                raise ValueError(f"signal {key} must be a finite number") from None
            if not math.isfinite(number):
                raise ValueError(f"signal {key} must be a finite number")
            values[key] = min(1.0, max(0.0, number))
        return PromotionSignals(**values)


# Matches the six documented OpenClaw signal weights so the source pattern stays
# traceable. Fractal keeps its own data model and does not copy OpenClaw storage.
# Read-only: a caller mutating a returned explanation must not rewrite policy
# for every later decision in the process.
PROMOTION_WEIGHTS = MappingProxyType({
    "relevance": 0.30,
    "frequency": 0.24,
    "query_diversity": 0.15,
    "recency": 0.15,
    "consolidation": 0.10,
    "conceptual_richness": 0.06,
})
PROMOTION_THRESHOLD = 0.75
MIN_RECALL_COUNT = 3
MIN_UNIQUE_QUERIES = 3


_MAX_COUNT = 10 ** 12


def _validate_count(value, label: str) -> int:
    # The cap keeps explanations JSON-serialisable: an unbounded int
    # (10**5000) was echoed verbatim and crashed json.dumps on the
    # int-to-string digit limit.
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < 0 or value > _MAX_COUNT:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def explain_promotion(
    signals: PromotionSignals,
    *,
    origin_class: str | OriginClass = OriginClass.OWNER,
    recall_count: int = 0,
    unique_queries: int = 0,
) -> dict:
    """Return an auditable, side-effect-free promotion decision.

    `untrusted` and `system` are structurally ineligible. Frequency can never
    promote them into durable memory. Eligible candidates must pass score,
    recall-count, and query-diversity gates together.
    """
    if type(signals) is not PromotionSignals:
        # Exact type only: a subclass overriding normalized() could
        # attest perfect signals the stored fields never had.
        raise TypeError("signals must be PromotionSignals")
    origin = _coerce_enum(OriginClass, origin_class, "origin_class")
    recall_count = _validate_count(recall_count, "recall_count")
    unique_queries = _validate_count(unique_queries, "unique_queries")
    normalized = signals.normalized()
    values = asdict(normalized)
    contributions = {
        key: round(values[key] * weight, 6)
        for key, weight in PROMOTION_WEIGHTS.items()
    }
    score = round(sum(contributions.values()), 6)

    blockers: list[str] = []
    if origin in {OriginClass.UNTRUSTED, OriginClass.SYSTEM}:
        blockers.append(f"origin_class={origin.value} is structurally ineligible")
    if recall_count < MIN_RECALL_COUNT:
        blockers.append(f"recall_count<{MIN_RECALL_COUNT}")
    if unique_queries < MIN_UNIQUE_QUERIES:
        blockers.append(f"unique_queries<{MIN_UNIQUE_QUERIES}")
    if score < PROMOTION_THRESHOLD:
        blockers.append(f"score<{PROMOTION_THRESHOLD}")

    decision = "PROMOTE_CANDIDATE" if not blockers else "KEEP_EPISODIC"
    return {
        "decision": decision,
        "score": score,
        "origin_class": origin.value,
        "recall_count": recall_count,
        "unique_queries": unique_queries,
        "thresholds": {
            "promote": PROMOTION_THRESHOLD,
            "min_recall_count": MIN_RECALL_COUNT,
            "min_unique_queries": MIN_UNIQUE_QUERIES,
        },
        "signals": values,
        "weights": dict(PROMOTION_WEIGHTS),
        "contributions": contributions,
        "blockers": blockers,
        "writes_performed": False,
    }


_MAX_UUID_CHARS = 200


def _clean_candidate_uuid(value) -> str | None:
    """Canonical candidate identity, or None when it cannot be trusted.

    A padded, zero-width, bidi or Cyrillic/Latin homoglyph variant of an
    existing uuid is a look-alike identity, not a second candidate: exact
    string dedupe let every variant promote separately. Pure Cyrillic or
    pure Latin ids stay valid; only the mix and format chars are refused.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > _MAX_UUID_CHARS:
        return None
    if any(ch.isspace() for ch in cleaned):
        return None
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
           for ch in cleaned):
        return None
    if is_mixed_script_identifier(cleaned):
        return None
    # Greek/fullwidth/combining look-alikes of a Latin id are the same
    # parallel-identity trick in another script: any non-ASCII letter
    # mixed with ASCII letters, or a form NFKC would rewrite (fullwidth,
    # ligatures, combining marks), is not a canonical identifier. Pure
    # Cyrillic/Greek ids stay valid.
    letters = [ch for ch in cleaned if ch.isalpha()]
    if any(ch.isascii() for ch in letters) \
            and any(not ch.isascii() for ch in letters):
        return None
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        return None
    return cleaned


def _invalid_candidate(uuid, reason: str) -> dict:
    return {
        "uuid": uuid,
        "explanation": {
            "decision": "KEEP_EPISODIC",
            "score": None,
            "blockers": [f"invalid candidate: {reason}"],
            "writes_performed": False,
        },
    }


def plan_consolidation(candidates: Iterable[dict]) -> dict:
    """Build a three-stage consolidation plan without mutating memory.

    collect: preserve source identity/origin
    patterns: group recurring themes at a higher layer
    promotion: evaluate candidates through explicit deterministic gates

    One malformed candidate never sinks the whole plan and never promotes:
    it is kept episodic with the reason named. A candidate without a usable
    uuid has no identity to promote, and a repeated uuid promotes at most
    once per plan (a repeat is not new evidence).
    """
    if isinstance(candidates, (str, bytes, dict)) or candidates is None:
        raise TypeError("candidates must be an iterable of candidate dicts")
    items = list(islice(iter(candidates), MAX_CONSOLIDATION_CANDIDATES + 1))
    if len(items) > MAX_CONSOLIDATION_CANDIDATES:
        raise ValueError(
            f"too many candidates: plan at most {MAX_CONSOLIDATION_CANDIDATES} per call"
        )
    evaluated = []
    seen_uuids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            evaluated.append(_invalid_candidate(None, "candidate is not an object"))
            continue
        raw_uuid = item.get("uuid")
        uuid = _clean_candidate_uuid(raw_uuid)
        if uuid is None:
            # Echo only a short inert string: a 100k-char or
            # newline-bearing "uuid" must not be copied verbatim into
            # every plan (and log) that rejects it.
            echo = raw_uuid if isinstance(raw_uuid, str) \
                and len(raw_uuid) <= _MAX_UUID_CHARS \
                and not any(unicodedata.category(ch)
                            in {"Cc", "Cf", "Cs", "Zl", "Zp"}
                            for ch in raw_uuid) else None
            reason = "missing uuid" if not (isinstance(raw_uuid, str) and raw_uuid.strip()) \
                else "uuid is not a canonical identifier"
            evaluated.append(_invalid_candidate(echo, reason))
            continue
        if uuid in seen_uuids:
            evaluated.append(_invalid_candidate(uuid, "duplicate uuid in plan"))
            continue
        seen_uuids.add(uuid)
        raw = item.get("signals", {})
        if not isinstance(raw, dict):
            evaluated.append(_invalid_candidate(uuid, "signals is not an object"))
            continue
        if len(raw) > 64:
            evaluated.append(_invalid_candidate(
                uuid, f"too many signal fields: {len(raw)}"))
            continue
        unknown = [key for key in raw if key not in PROMOTION_WEIGHTS]
        if unknown:
            # Bounded inert echo: joining every unknown name verbatim
            # copied megabytes of attacker text into the plan.
            shown = ", ".join(
                "".join(ch if ch.isprintable() else "?"
                        for ch in str(key)[:40])
                for key in unknown[:5])
            suffix = f" (+{len(unknown) - 5} more)" if len(unknown) > 5 else ""
            evaluated.append(_invalid_candidate(
                uuid, f"unknown signal fields: {shown}{suffix}"))
            continue
        try:
            explanation = explain_promotion(
                PromotionSignals(**{
                    field: raw.get(field, 0.0)
                    for field in PROMOTION_WEIGHTS
                }),
                origin_class=item.get("origin_class", OriginClass.UNTRUSTED.value),
                recall_count=item.get("recall_count", 0),
                unique_queries=item.get("unique_queries", 0),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            evaluated.append(_invalid_candidate(uuid, str(exc)))
            continue
        evaluated.append({"uuid": uuid, "explanation": explanation})
    return {
        "mode": "DRY_RUN",
        "stages": ["collect", "patterns", "promotion"],
        "candidate_count": len(items),
        "candidates": evaluated,
        "writes_performed": False,
    }
