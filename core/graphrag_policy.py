"""Bounded GraphRAG-inspired retrieval policy.

This module adds routing and synthesis policy only. It does not introduce a
second graph, database, ingestion path, or truth authority. All retrieval stays
on the existing Graphiti + Neo4j memory substrate.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from enum import Enum


class RetrievalMode(str, Enum):
    AUTO = "auto"
    LOCAL = "local"
    GLOBAL = "global"
    DRIFT = "drift"


@dataclass(frozen=True)
class RetrievalPlan:
    requested_mode: RetrievalMode
    effective_mode: RetrievalMode
    use_episodes: bool
    use_entities: bool
    use_edges: bool
    use_communities: bool
    community_weight: float
    local_weight: float
    reason: str
    authoritative: bool = False
    writes_performed: bool = False

    def __post_init__(self) -> None:
        # A plan is a routing decision, never a truth/write authority, and its
        # weights multiply retrieval scores: a forged plan must not be able to
        # smuggle authoritative=True or NaN/negative weights into ranking.
        for name in ("requested_mode", "effective_mode"):
            if not isinstance(getattr(self, name), RetrievalMode):
                raise TypeError(f"{name} must be a RetrievalMode")
        if self.effective_mode is RetrievalMode.AUTO:
            raise ValueError("effective_mode must resolve to local|global|drift")
        for name in ("use_episodes", "use_entities", "use_edges", "use_communities"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        for name in ("community_weight", "local_weight"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")
        if len(self.reason) > 200 or any(
            unicodedata.category(ch).startswith("C") for ch in self.reason
        ):
            # Reason lands in receipts/logs: no bidi/newline forgery, no flood.
            raise ValueError("reason must be short and control-free")
        if self.authoritative is not False or self.writes_performed is not False:
            raise ValueError("a retrieval plan is never authoritative and performs no writes")


# Cues match whole words (or word-initial stems for inflected forms), never
# bare substrings: "show"/"however" must not read as "how", "какой" as "как",
# "общежитие"/"общение" as "общ…", "wholesale" as "whole", "disconnected" as
# "connect". A false GLOBAL is the costly direction: it discards local memory.
_GLOBAL_WORDS = frozenset({
    "overall", "across", "whole", "global", "theme", "themes", "patterns",
    "trends", "entire", "corpus",
    "общий", "общая", "общее", "общие", "общего", "общей", "общем", "общих",
    "общую", "общим", "тема", "темы", "теме", "тему", "темой", "тем",
})
_GLOBAL_STEMS = ("тенденц",)
_GLOBAL_PHRASES = ("main themes", "в целом", "по всему", "во всех")

_DRIFT_WORDS = frozenset({
    "why", "how", "relationship", "relationships", "compare", "impact",
    "because", "почему", "как",
})
_DRIFT_STEMS = ("connect", "связ", "сравн", "влиян", "причин")

_WORD_RE = re.compile(r"[a-zа-яё]+")


def _coerce_mode(mode: str | RetrievalMode | None) -> RetrievalMode:
    if isinstance(mode, RetrievalMode):
        return mode
    if mode is None:
        return RetrievalMode.AUTO
    if not isinstance(mode, str):
        raise TypeError("retrieval mode must be auto|local|global|drift")
    value = mode.strip().lower()
    if not value:
        return RetrievalMode.AUTO
    try:
        return RetrievalMode(value)
    except ValueError as exc:
        raise ValueError("retrieval mode must be auto|local|global|drift") from exc


def _has_cue(words: set[str], normalized: str, exact, stems, phrases=()) -> bool:
    if words & exact:
        return True
    if stems and any(word.startswith(stems) for word in words):
        return True
    return any(phrase in normalized for phrase in phrases)


def plan_retrieval(query: str, mode: str | RetrievalMode | None = None) -> RetrievalPlan:
    """Choose a bounded read-side mode using deterministic query cues."""
    requested = _coerce_mode(mode)
    if query is None:
        raise ValueError("query is empty")
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if len(query) > 200_000:
        raise ValueError("query is too large to plan retrieval")
    normalized = " ".join(query.lower().split())
    if not normalized:
        raise ValueError("query is empty")

    effective = requested
    reason = f"explicit_{requested.value}"
    if requested is RetrievalMode.AUTO:
        words = set(_WORD_RE.findall(normalized))
        if _has_cue(words, normalized, _GLOBAL_WORDS, _GLOBAL_STEMS, _GLOBAL_PHRASES):
            effective = RetrievalMode.GLOBAL
            reason = "auto_global_corpus_or_theme_cue"
        elif _has_cue(words, normalized, _DRIFT_WORDS, _DRIFT_STEMS):
            effective = RetrievalMode.DRIFT
            reason = "auto_drift_relational_or_explanatory_cue"
        else:
            effective = RetrievalMode.LOCAL
            reason = "auto_local_default"

    if effective is RetrievalMode.LOCAL:
        return RetrievalPlan(requested, effective, True, True, True, False, 0.0, 1.0, reason)
    if effective is RetrievalMode.GLOBAL:
        return RetrievalPlan(requested, effective, False, False, False, True, 1.0, 0.0, reason)
    if effective is RetrievalMode.DRIFT:
        return RetrievalPlan(requested, effective, True, True, True, True, 0.45, 0.55, reason)
    raise AssertionError("AUTO must resolve to a concrete retrieval mode")


_COLLECTIONS = ("episodes", "entities", "edges", "communities")
_APPLIED_ATTR = "_graphrag_weights_applied"


def _clean_score(item: dict) -> float:
    """A malformed retrieval score demotes the item; it must not crash recall
    or poison sorting (NaN) for every other item."""
    value = item.get("score", 0.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    # Retrieval scores are small; an absurd magnitude would pin the item
    # at the top of every ranking forever.
    return max(-1e6, min(1e6, float(value)))


def apply_mode_weights(result, plan: RetrievalPlan):
    """Reweight an existing SearchResult without creating new evidence.

    The underlying Graphiti scores remain retrieval scores. This function only
    changes application-side ranking for context assembly. Applying the same
    plan twice is a no-op (weights must not compound); applying a different
    plan to an already-weighted result fails visibly instead of silently
    squaring the ranking.
    """
    if not isinstance(plan, RetrievalPlan):
        raise TypeError("plan must be a RetrievalPlan")

    # Validate every collection before mutating anything, so a malformed
    # result is rejected whole rather than half-weighted.
    collections: dict[str, list] = {}
    for name in _COLLECTIONS:
        collection = getattr(result, name, None)
        if not isinstance(collection, list) or not all(
            isinstance(item, dict) for item in collection
        ):
            raise TypeError(f"result.{name} must be a list of dicts")
        collections[name] = collection

    signature = (
        plan.use_episodes, plan.use_entities, plan.use_edges,
        plan.use_communities, plan.community_weight, plan.local_weight,
        plan.requested_mode, plan.effective_mode,
    )
    already = getattr(result, _APPLIED_ATTR, None)
    if already is not None:
        if already == signature:
            return result
        raise ValueError("mode weights already applied to this result with a different plan")

    # AUTO chose GLOBAL from a cue, not the user: if no community context
    # exists, discarding the local evidence would answer from nothing.
    # An explicit GLOBAL request keeps its honest empty result.
    auto_global_fallback = (
        plan.requested_mode is RetrievalMode.AUTO
        and plan.effective_mode is RetrievalMode.GLOBAL
        and not collections["communities"]
        and any(collections[name] for name in ("episodes", "entities", "edges"))
    )

    keep = {
        "episodes": plan.use_episodes or auto_global_fallback,
        "entities": plan.use_entities or auto_global_fallback,
        "edges": plan.use_edges or auto_global_fallback,
        "communities": plan.use_communities,
    }
    weights = {
        "episodes": 1.0 if auto_global_fallback else plan.local_weight,
        "entities": 1.0 if auto_global_fallback else plan.local_weight,
        "edges": 1.0 if auto_global_fallback else plan.local_weight,
        "communities": plan.community_weight,
    }
    # Preflight the totals writes before mutating any collection: a
    # result whose totals reject assignment must fail whole, not leave
    # half-weighted collections behind.
    final_lengths = {
        name: len(collections[name]) if keep[name] else 0 for name in _COLLECTIONS
    }
    result.total_episodes = final_lengths["episodes"]
    result.total_entities = final_lengths["entities"]
    result.total_edges = final_lengths["edges"]
    result.total_communities = final_lengths["communities"]

    weighted: set[int] = set()
    for name in _COLLECTIONS:
        collection = collections[name]
        if not keep[name]:
            collection.clear()
            continue
        weight = weights[name]
        for item in collection:
            if id(item) in weighted:
                continue  # same dict in two collections: weight once
            weighted.add(id(item))
            item["score"] = _clean_score(item) * weight
        collection.sort(key=lambda item: item["score"], reverse=True)

    result.total_episodes = len(collections["episodes"])
    result.total_entities = len(collections["entities"])
    result.total_edges = len(collections["edges"])
    result.total_communities = len(collections["communities"])
    try:
        setattr(result, _APPLIED_ATTR, signature)
    except Exception:
        pass  # a frozen/slotted result still gets correct single application
    return result
