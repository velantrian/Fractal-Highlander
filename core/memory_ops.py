"""High-level memory service built on one Graphiti ingest and retrieval contract."""

from __future__ import annotations

import asyncio
import logging
import math
import unicodedata
from collections import deque
from datetime import datetime

from core.config import get_config
from typing import Any, Dict, List, Optional

from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
from graphiti_core.search.search_filters import ComparisonOperator, DateFilter, SearchFilters

from core.datetime_utils import dt_to_iso, normalize_dt
from core.erasure_guard import RAW_TEXT, admit_search_candidates, candidate_key
from core.graphrag_policy import apply_mode_weights, plan_retrieval
from core.recall_telemetry import record_recall
from core.text_utils import is_correction_text, is_mixed_script_identifier
from core.types import ContextResult, SearchResult
from experience.writer import ingest_experience
from knowledge.ingest import (
    MEMORY_TYPES,
    _infer_memory_type,
    ingest_text_document,
    resolve_group_id,
)

logger = logging.getLogger(__name__)
_recent_memories: dict[str, deque] = {}
# Per-user deques are bounded, but the user map itself must be too:
# otherwise every distinct user_id leaks an entry for the process life.
_RECENT_USERS_MAX = 1000
# Bounds for hostile/broken graph results: iterating an endless bucket in
# a sync loop blocks the event loop, so no timeout can interrupt it, and
# one non-plain field used to crash the whole search in result copying.
_MAX_SCOPES = 16
_MAX_BUCKET_ITEMS = 2500
_MAX_CANDIDATES = 10_000  # matches the admission gate's own cap
_MAX_RAW_TEXT = 1_000_000  # freshness proof per field; longer = unprovable
_MAX_DISPLAY_TEXT = 8000
_MAX_ID_RAW = 4096
_MAX_LABEL_RAW = 4096
_MAX_QUERY_RAW = 200_000
_INVISIBLE = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def _plain(value: Any, max_raw: int) -> str | None:
    """Rebuild a str without subclass hooks (lying strip/len/eq/hash).

    Length is read through the base class first, so an oversized value
    is refused before any copy is made. A LyingStr("evil\\nuser") whose
    strip() returns "clean-user" must not become that other identity.
    """
    if not isinstance(value, str) or str.__len__(value) > max_raw:
        return None
    return str.__getitem__(value, slice(None))


def _clean_id(value: Any, field: str) -> str:
    plain = _plain(value, _MAX_ID_RAW)
    if plain is None:
        raise ValueError(f"{field} must be a clean single-line id")
    cleaned = unicodedata.normalize("NFKC", plain).strip()
    if (
        not cleaned
        or len(cleaned) > 512
        or any(unicodedata.category(ch) in _INVISIBLE for ch in cleaned)
        or is_mixed_script_identifier(cleaned)
    ):
        raise ValueError(f"{field} must be a clean single-line id")
    return cleaned


def _clean_label(value: Any, field: str) -> str:
    """Free label (source_description): bilingual ok, invisible not."""
    plain = _plain(value, _MAX_LABEL_RAW)
    if plain is None:
        raise ValueError(f"{field} must be a string")
    cleaned = unicodedata.normalize("NFKC", plain).strip()
    if any(unicodedata.category(ch) in _INVISIBLE for ch in cleaned):
        raise ValueError(f"{field} must be a single-line label")
    return cleaned


def _field_text(value: Any, *, cap: int = _MAX_DISPLAY_TEXT) -> str:
    """Plain display text from a graph row; anything else is empty.

    A non-str field (object with a huge/lying __str__) must neither be
    rendered nor crash the whole search; it simply carries no text.
    """
    plain = _plain(value, _MAX_RAW_TEXT)
    return plain[:cap] if plain is not None else ""


def _raw_text(value: Any) -> str | None:
    """Exact freshness-proof text, or None when it cannot be proven."""
    return _plain(value, _MAX_RAW_TEXT)


def _raw_or_empty(value: Any) -> str | None:
    return "" if value is None else _raw_text(value)


def _bounded_bucket(value: Any) -> list:
    """Snapshot at most _MAX_BUCKET_ITEMS rows from a list/tuple bucket.

    Base-class slicing ignores a subclass's lying __iter__; generators,
    strings and dicts are not result buckets and yield nothing instead
    of hanging or iterating characters/keys.
    """
    if isinstance(value, list):
        return list.__getitem__(value, slice(_MAX_BUCKET_ITEMS))
    if isinstance(value, tuple):
        return list(tuple.__getitem__(value, slice(_MAX_BUCKET_ITEMS)))
    return []


def _validate_budget(limit_name: str, limit: Any, timeout_seconds: Any) -> None:
    """Reject budgets that would silently disable the deadline.

    NaN passes ``<= 0`` comparisons and inf means "no deadline" while
    looking bounded; bool/str are caller bugs, not budgets.
    """
    # Exact types: an int subclass with a lying __index__ (5 -> 10**9)
    # or a float subclass lying to isfinite is not a budget.
    if type(limit) is not int or not 1 <= limit <= 1_000_000:
        raise ValueError(f"{limit_name} must be an int >= 1")
    if timeout_seconds is not None and (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 3600
    ):
        raise ValueError("timeout_seconds must be a finite number > 0")


def clear_recent_memories(user_id: str) -> int:
    # Plain rebuild first: a str subclass whose __hash__ equals a
    # victim's and __eq__ always answers True would clear their cache.
    plain = _plain(user_id, _MAX_ID_RAW)
    if plain is None:
        return 0
    try:
        key = _clean_id(plain, "user_id")
    except ValueError:
        return 0
    memories = _recent_memories.pop(key, None)
    return len(memories) if memories is not None else 0


def _score(scores: list, index: int, default: float) -> float:
    # A NaN/inf/bool reranker score would poison ranking comparisons
    # (NaN sorts arbitrarily, inf always wins); fall back to default.
    # Exact numeric types only, clamped so later boosts (x1.3, +0.5)
    # cannot overflow a finite 1e308 into an always-winning inf.
    if index < len(scores):
        value = scores[index]
        if type(value) not in (int, float):
            return default
        number = float(value)
        if not math.isfinite(number):
            return default
        return max(-1000.0, min(1000.0, number))
    return default


def _identity(item: Any) -> str | None:
    """Missing/dirty source identity is not evidence; never fabricate."""
    try:
        return _clean_id(getattr(item, "uuid", None), "uuid")
    except ValueError:
        return None


def _in_scope(item: Any, scope: str) -> bool:
    """Exact plain group match; a missing group is not minted into scope."""
    plain = _plain(getattr(item, "group_id", None), _MAX_ID_RAW)
    return plain is not None and plain.strip() == scope


def _merge_best(target: dict[str, dict], item: dict, scope: str) -> None:
    if item.get("group_id") != scope:
        return
    key = item["uuid"]
    current = target.get(key)
    if current is None or item.get("score", 0.0) > current.get("score", 0.0):
        target[key] = item


class MemoryOps:
    """Single memory service for ingestion, scoped search, and context building."""

    def __init__(self, graphiti, user_id: str):
        if graphiti is None:
            raise ValueError("graphiti is required")
        self.graphiti = graphiti
        self.user_id = _clean_id(user_id, "user_id")

    async def ingest_pipeline(
        self,
        text: str,
        *,
        source_description: str = "ingest_pipeline",
        memory_type: str = "knowledge",
        group_id: Optional[str] = None,
        origin_class: Optional[str] = None,
        read_receipt: Any = None,
    ) -> Dict[str, Any]:
        """Delegate to the canonical Graphiti-native ingestion path."""
        plain_text = _plain(text, 16_000_000)
        if plain_text is None or not plain_text.strip():
            raise ValueError("text must be a non-empty string")
        source = _clean_label(source_description, "source_description")
        plain_type = _plain(memory_type, _MAX_ID_RAW)
        if plain_type is None:
            raise ValueError("memory_type must be a string")
        target_group = (
            _clean_id(group_id, "group_id")
            if group_id is not None
            else _clean_id(resolve_group_id(plain_type), "group_id")
        )
        return await ingest_text_document(
            self.graphiti,
            plain_text,
            source_description=source,
            user_id=self.user_id,
            group_id=target_group,
            origin_class=origin_class,
            **({} if read_receipt is None else {"read_receipt": read_receipt}),
        )

    async def remember_text(
        self,
        text: str,
        *,
        memory_type: Optional[str] = None,
        source_description: Optional[str] = None,
        origin_class: Optional[str] = None,
        read_receipt: Any = None,
    ) -> Dict[str, Any]:
        plain_text = _plain(text, 16_000_000)
        if plain_text is None:
            raise ValueError("text must be a string")
        plain_type = _plain(memory_type, _MAX_ID_RAW) if memory_type is not None else None
        if memory_type is not None and plain_type is None:
            raise ValueError("memory_type must be a string")
        source = (
            _clean_label(source_description, "source_description")
            if source_description is not None
            else None
        )
        cleaned = plain_text.strip()
        if not cleaned:
            raise ValueError("text is empty")

        routed_type = plain_type or _infer_memory_type(cleaned, source or "")
        if routed_type not in MEMORY_TYPES:
            raise ValueError(f"invalid memory_type: {routed_type!r}")

        result = await self.ingest_pipeline(
            cleaned,
            source_description=source or "memory_ops",
            memory_type=routed_type,
            origin_class=origin_class,
            **({} if read_receipt is None else {"read_receipt": read_receipt}),
        )
        # Base-class get: a dict subclass must not forge "complete" and
        # poison the recent cache with a write that never landed.
        completeness = dict.get(result, "completeness") if isinstance(result, dict) else None
        if completeness == "complete":
            max_size = get_config().app.recent_memories_max_size
            if type(max_size) is int and max_size > 0:
                max_size = min(max_size, 10_000)
                if self.user_id not in _recent_memories and len(_recent_memories) >= _RECENT_USERS_MAX:
                    _recent_memories.pop(next(iter(_recent_memories)), None)
                memories = _recent_memories.get(self.user_id)
                if memories is None or memories.maxlen != max_size:
                    kept = list(memories)[-max_size:] if memories else []
                    memories = deque(kept, maxlen=max_size)
                    _recent_memories[self.user_id] = memories
                # Bounded copy: the cache is a recent window, not an
                # unbounded second store of whole documents.
                memories.append({"text": cleaned[:_MAX_DISPLAY_TEXT], "memory_type": routed_type, "source_description": source, "timestamp": datetime.now().isoformat()})
        return result

    async def remember_experience(
        self,
        experience_data: Dict[str, Any],
        source_description: Optional[str] = None,
    ) -> Dict[str, Any]:
        from experience.models import ExperienceIngestRequest

        if source_description is not None and _clean_label(
            source_description, "source_description"
        ):
            # The experience schema has no source field; silently
            # dropping provenance the caller supplied is not honest.
            raise ValueError("source_description is not supported for experience")
        if isinstance(experience_data, dict):
            # Base-class snapshot: a dict subclass's lying items()/keys
            # must not smuggle fields past the strict model.
            items = list(dict.items(experience_data))
            if len(items) > 64 or any(
                _plain(key, 128) is None for key, _ in items
            ):
                raise ValueError("experience_data must be a plain mapping")
            request = ExperienceIngestRequest(
                **{_plain(key, 128): value for key, value in items}
            )
        elif isinstance(experience_data, ExperienceIngestRequest):
            request = experience_data
        else:
            raise TypeError("experience_data must be a dict or ExperienceIngestRequest")
        return await ingest_experience(self.graphiti, request)

    def _resolve_scopes(self, scopes: Optional[List[str]]) -> list[str]:
        # A bare string is one scope name, not an iterable of scopes:
        # iterating it would search namespaces "p", "e", "r", ...
        if scopes is not None and not isinstance(scopes, (list, tuple)):
            raise ValueError("scopes must be a list of scope names")
        # Base-class snapshot + count cap: a lying/endless scope list
        # must not fan out into thousands of concurrent graph searches.
        requested = (
            ["personal", "project", "knowledge", "experience"]
            if scopes is None
            else _bounded_bucket(scopes)
        )
        if scopes is not None and (
            (isinstance(scopes, list) and list.__len__(scopes) > _MAX_SCOPES)
            or (isinstance(scopes, tuple) and tuple.__len__(scopes) > _MAX_SCOPES)
        ):
            raise ValueError("too many scopes")
        if not requested:
            raise ValueError("explicit empty scopes are not allowed")
        resolved = []
        for raw_scope in requested:
            scope = _clean_id(raw_scope, "scope")
            group_id = (
                _clean_id(resolve_group_id(scope), "group_id")
                if scope in MEMORY_TYPES
                else scope
            )
            if group_id not in resolved:
                resolved.append(group_id)
        return resolved

    @staticmethod
    def _temporal_filter(as_of: Optional[datetime]) -> SearchFilters:
        if as_of is None:
            return SearchFilters(
                invalid_at=[[
                    DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)
                ]]
            )
        return SearchFilters(
            valid_at=[[
                DateFilter(date=as_of, comparison_operator=ComparisonOperator.less_than_equal)
            ]],
            invalid_at=[
                [DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)],
                [DateFilter(date=as_of, comparison_operator=ComparisonOperator.greater_than)],
            ],
        )

    async def _search_scope(self, query: str, scope: str, search_filter: SearchFilters):
        return await self.graphiti.search_(
            query=query,
            config=COMBINED_HYBRID_SEARCH_RRF,
            group_ids=[scope],
            search_filter=search_filter,
        )

    async def search_memory(
        self,
        query: str,
        *,
        scopes: Optional[List[str]] = None,
        limit: int = 10,
        include_episodes: bool = True,
        include_entities: bool = True,
        as_of: Optional[datetime] = None,
        retrieval_mode: str = "auto",
        timeout_seconds: Optional[float] = None,
    ) -> SearchResult:
        """Search each namespace independently, merge, then apply read-side intent.

        ``timeout_seconds`` is a total graph-work budget: each scope gets at
        most 80% of it, so one slow scope lands in ``failed_scopes`` instead
        of cancelling the scopes that already answered; the erasure
        admission check keeps the remaining budget and is never skipped —
        if it cannot finish in time this raises ``TimeoutError`` rather
        than returning unadmitted candidates.

        Cross-namespace retrieval does not create or traverse SAME_AS bridges.
        Each Graphiti call is explicitly bound to one group_id. GraphRAG-inspired
        LOCAL/GLOBAL/DRIFT behavior is applied only after this canonical search;
        it never creates a second retrieval or persistence authority.
        """
        _validate_budget("limit", limit, timeout_seconds)
        if not isinstance(include_episodes, bool) or not isinstance(include_entities, bool):
            raise ValueError("include_episodes/include_entities must be bool")
        if as_of is not None and not isinstance(as_of, datetime):
            raise ValueError("as_of must be a datetime")
        deadline = (
            asyncio.get_running_loop().time() + timeout_seconds
            if timeout_seconds is not None else None
        )
        plain_query = _plain(query, _MAX_QUERY_RAW)
        if plain_query is None:
            raise ValueError("query must be a string")
        query = plain_query.strip()
        if not query:
            return SearchResult()
        if isinstance(retrieval_mode, str):
            plain_mode = _plain(retrieval_mode, 128)
            if plain_mode is None:
                raise ValueError("retrieval_mode must be a string")
            retrieval_mode = plain_mode

        plan = plan_retrieval(query, retrieval_mode)
        resolved_scopes = self._resolve_scopes(scopes)
        temporal_filter = self._temporal_filter(as_of)

        async def search_one(scope: str):
            if deadline is None:
                return await self._search_scope(query, scope, temporal_filter)
            # Reserve the tail of the budget for admission; a scope that
            # overruns is a failed scope, not a veto over the fast ones.
            scope_budget = max(0.0, (deadline - asyncio.get_running_loop().time()) * 0.8)
            return await asyncio.wait_for(
                self._search_scope(query, scope, temporal_filter), timeout=scope_budget
            )

        raw_results = await asyncio.gather(
            *(search_one(scope) for scope in resolved_scopes),
            return_exceptions=True,
        )

        failed_scopes = [
            scope
            for scope, result in zip(resolved_scopes, raw_results)
            if isinstance(result, Exception)
        ]
        if resolved_scopes and len(failed_scopes) == len(resolved_scopes):
            if all(isinstance(result, (TimeoutError, asyncio.TimeoutError)) for result in raw_results):
                raise TimeoutError(
                    "memory retrieval timed out for all requested scopes: "
                    + ", ".join(failed_scopes)
                )
            raise RuntimeError(
                "memory retrieval failed for all requested scopes: "
                + ", ".join(failed_scopes)
            )

        episodes: dict[str, dict] = {}
        entities: dict[str, dict] = {}
        edges: dict[str, dict] = {}
        communities: dict[str, dict] = {}
        processed = 0  # global row budget across scopes/buckets

        for scope, result in zip(resolved_scopes, raw_results):
            if isinstance(result, Exception):
                logger.warning("Search failed for scope=%s: %s", scope, type(result).__name__)
                continue
            if processed >= _MAX_CANDIDATES:
                break

            if include_episodes:
                episode_scores = _bounded_bucket(
                    getattr(result, "episode_reranker_scores", None))
                for index, episode in enumerate(
                        _bounded_bucket(getattr(result, "episodes", None))):
                    processed += 1
                    if processed > _MAX_CANDIDATES:
                        break
                    source_uuid = _identity(episode)
                    if source_uuid is None or not _in_scope(episode, scope):
                        continue
                    content = _raw_text(getattr(episode, "content", None))
                    if content is None or not content.strip():
                        content = _raw_text(getattr(episode, "summary", None))
                    if content is None or not content.strip():
                        continue
                    episode_kind = _field_text(
                        getattr(episode, "episode_kind", None), cap=512)
                    source_description = _field_text(
                        getattr(episode, "source_description", None), cap=512)
                    score = _score(episode_scores, index, 0.6)
                    if episode_kind == "chat_turn" or source_description == "chat":
                        score *= 0.3
                    if episode_kind == "chat_summary":
                        score *= 1.3
                    correction = is_correction_text(content[:_MAX_DISPLAY_TEXT])
                    if correction:
                        score += 0.5
                    created = normalize_dt(getattr(episode, "created_at", None))
                    item = {
                        "uuid": source_uuid,
                        "content": content[:_MAX_DISPLAY_TEXT],
                        "name": _field_text(getattr(episode, "name", None)) or "Episode",
                        "score": score,
                        "type": "episode",
                        "group_id": scope,
                        "is_correction": correction,
                        "episode_kind": episode_kind,
                        "source_description": source_description,
                        "created_at": dt_to_iso(created),
                        RAW_TEXT: [content, ""],  # exact, before display cut
                    }
                    _merge_best(episodes, item, scope)

            if include_entities:
                node_scores = _bounded_bucket(
                    getattr(result, "node_reranker_scores", None))
                for index, node in enumerate(
                        _bounded_bucket(getattr(result, "nodes", None))):
                    processed += 1
                    if processed > _MAX_CANDIDATES:
                        break
                    source_uuid = _identity(node)
                    if source_uuid is None or not _in_scope(node, scope):
                        continue
                    raw_name = _raw_or_empty(getattr(node, "name", None))
                    raw_summary = _raw_or_empty(getattr(node, "summary", None))
                    if raw_name is None or raw_summary is None:
                        continue  # freshness unprovable at this size/type
                    item = {
                        "uuid": source_uuid,
                        "name": raw_name[:_MAX_DISPLAY_TEXT],
                        "summary": raw_summary[:_MAX_DISPLAY_TEXT],
                        "score": _score(node_scores, index, 0.7),
                        "type": "entity",
                        "group_id": scope,
                    }
                    item[RAW_TEXT] = [raw_name, raw_summary]
                    _merge_best(entities, item, scope)

            edge_scores = _bounded_bucket(
                getattr(result, "edge_reranker_scores", None))
            for index, edge in enumerate(
                    _bounded_bucket(getattr(result, "edges", None))):
                processed += 1
                if processed > _MAX_CANDIDATES:
                    break
                source_uuid = _identity(edge)
                if source_uuid is None or not _in_scope(edge, scope):
                    continue
                raw_fact = _raw_or_empty(getattr(edge, "fact", None))
                raw_name = _raw_text(getattr(edge, "name", None))
                if raw_fact is None or (getattr(edge, "name", None) is not None
                                        and raw_name is None):
                    continue
                item = {
                    "uuid": source_uuid,
                    "fact": raw_fact[:_MAX_DISPLAY_TEXT],
                    "subject": _field_text(
                        getattr(edge, "subject", None)
                        or getattr(edge, "source_name", None), cap=512) or None,
                    "object": _field_text(
                        getattr(edge, "object", None)
                        or getattr(edge, "target_name", None), cap=512) or None,
                    "relationship_type": _field_text(
                        getattr(edge, "relationship_type", None)
                        or getattr(edge, "type", None)
                        or getattr(edge, "rel_type", None), cap=512) or None,
                    "name": raw_name[:_MAX_DISPLAY_TEXT] if raw_name else None,
                    "score": _score(edge_scores, index, 0.5),
                    "type": "edge",
                    "group_id": scope,
                }
                item[RAW_TEXT] = [raw_fact, raw_name or ""]
                _merge_best(edges, item, scope)

            community_scores = _bounded_bucket(
                getattr(result, "community_reranker_scores", None))
            for index, community in enumerate(
                    _bounded_bucket(getattr(result, "communities", None))):
                processed += 1
                if processed > _MAX_CANDIDATES:
                    break
                source_uuid = _identity(community)
                if source_uuid is None or not _in_scope(community, scope):
                    continue
                raw_name = _raw_or_empty(getattr(community, "name", None))
                raw_summary = _raw_or_empty(getattr(community, "summary", None))
                if raw_name is None or raw_summary is None:
                    continue
                item = {
                    "uuid": source_uuid,
                    "name": raw_name[:_MAX_DISPLAY_TEXT],
                    "summary": raw_summary[:_MAX_DISPLAY_TEXT],
                    "score": _score(community_scores, index, 0.4),
                    "type": "community",
                    "group_id": scope,
                }
                item[RAW_TEXT] = [raw_name, raw_summary]
                _merge_best(communities, item, scope)

        candidates = [item for bucket in (episodes, entities, edges, communities)
                      for item in bucket.values()]
        if deadline is None:
            admitted = await admit_search_candidates(self.graphiti, candidates)
        else:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("memory admission exceeded the retrieval budget")
            # Admission is the erasure/freshness gate: bounded, never skipped.
            try:
                admitted = await asyncio.wait_for(
                    admit_search_candidates(self.graphiti, candidates), timeout=remaining
                )
            except asyncio.TimeoutError as exc:  # py3.10: distinct from builtin
                raise TimeoutError(
                    "memory admission exceeded the retrieval budget") from exc

        def ranked(values: dict[str, dict]) -> list[dict]:
            return sorted(
                ({k: v for k, v in item.items() if k != RAW_TEXT}      # internal; never part of a result
                 for item in values.values() if candidate_key(item) in admitted),
                key=lambda item: item.get("score", 0.0),
                reverse=True,
            )[:limit]

        result = SearchResult(
            episodes=ranked(episodes),
            entities=ranked(entities),
            edges=ranked(edges),
            communities=ranked(communities),
            failed_scopes=failed_scopes,
        )
        result.total_episodes = len(result.episodes)
        result.total_entities = len(result.entities)
        result.total_edges = len(result.edges)
        result.total_communities = len(result.communities)
        apply_mode_weights(result, plan)
        logger.debug(
            "GraphRAG retrieval mode applied",
            extra={
                "requested_mode": plan.requested_mode.value,
                "effective_mode": plan.effective_mode.value,
                "reason": plan.reason,
                "scopes": resolved_scopes,
                "failed_scopes": failed_scopes,
            },
        )
        return result

    async def build_context_for_query(
        self,
        query: str,
        *,
        scopes: Optional[List[str]] = None,
        max_tokens: int = 4000,
        include_episodes: bool = True,
        include_entities: bool = True,
        as_of: Optional[datetime] = None,
        retrieval_mode: str = "auto",
        timeout_seconds: Optional[float] = None,
    ) -> ContextResult:
        _validate_budget("max_tokens", max_tokens, timeout_seconds)
        deadline = (
            asyncio.get_running_loop().time() + timeout_seconds
            if timeout_seconds is not None else None
        )

        result = await self.search_memory(
            query,
            scopes=scopes,
            limit=10,
            include_episodes=include_episodes,
            include_entities=include_entities,
            as_of=as_of,
            retrieval_mode=retrieval_mode,
            # Keep a tail for rendering + telemetry so a slow telemetry
            # write cannot cancel a context that is already built.
            timeout_seconds=(
                max(0.001, timeout_seconds * 0.9) if timeout_seconds is not None else None
            ),
        )

        rows: dict[str, list[tuple[str, str]]] = {
            "episodes": [],
            "entities": [],
            "edges": [],
            "communities": [],
        }

        for episode in result.episodes:
            kind = episode.get("episode_kind", "")
            if kind == "chat_turn" and not episode.get("is_correction", False):
                continue
            content = (episode.get("content") or "").strip()
            source_id = str(episode.get("uuid") or "").strip()
            if not content or not source_id:
                continue
            label = "Предыдущие обсуждения" if kind == "chat_summary" else "Память"
            if episode.get("is_correction"):
                label = "Обновление"
            rows["episodes"].append((f"- {label}: {content[:600]}", source_id))
            if len(rows["episodes"]) >= 4:
                break

        for entity in result.entities[:5]:
            name = (entity.get("name") or "").strip()
            source_id = str(entity.get("uuid") or "").strip()
            if not name or not source_id:
                continue
            summary = (entity.get("summary") or "").strip()
            rows["entities"].append(
                (f"- {name[:300]}" + (f": {summary[:300]}" if summary else ""), source_id)
            )

        for edge in result.edges[:8]:
            source_id = str(edge.get("uuid") or "").strip()
            if not source_id:
                continue
            subject = edge.get("subject")
            target = edge.get("object")
            relation = edge.get("relationship_type")
            fact = (edge.get("fact") or "").strip()
            if subject and target and relation:
                rows["edges"].append((f"- {str(subject)[:200]} — {str(relation)[:200]} → {str(target)[:200]}", source_id))
            elif fact:
                rows["edges"].append((f"- {fact[:300]}", source_id))

        for community in result.communities[:3]:
            source_id = str(community.get("uuid") or "").strip()
            if not source_id:
                continue
            name = (community.get("name") or "").strip()
            summary = (community.get("summary") or "").strip()
            if name or summary:
                rows["communities"].append(
                    (
                        f"- {(name or 'Community')[:240]}" + (f": {summary[:240]}" if summary else ""),
                        source_id,
                    )
                )

        titles = {
            "episodes": "## Эпизоды\n",
            "entities": "## Сущности\n",
            "edges": "## Связи и факты\n",
            "communities": "## Сообщества\n",
        }
        parts: list[tuple[str, str | None, str | None]] = []
        for key in ("episodes", "entities", "edges", "communities"):
            if not rows[key]:
                continue
            if parts:
                parts.append(("\n\n", None, None))
            parts.append((titles[key], None, None))
            for index, (line, source_id) in enumerate(rows[key]):
                if index:
                    parts.append(("\n", None, None))
                parts.append((line, source_id, key))

        max_chars = max_tokens * 4
        remaining = max_chars
        rendered: list[str] = []
        visible_ids: list[str] = []
        sources = {"episodes": 0, "entities": 0, "edges": 0, "communities": 0}
        truncated = False

        for part, source_id, source_kind in parts:
            if remaining <= 0:
                truncated = True
                break
            piece = part[:remaining]
            if piece:
                rendered.append(piece)
                # A source is exposed only if its source-specific line fits in
                # full. Prefix-only or partially truncated text must not count
                # as evidence that this object reached the model context.
                if (
                    source_id
                    and source_kind
                    and len(piece) == len(part)
                    and source_id not in visible_ids
                ):
                    visible_ids.append(source_id)
                    sources[source_kind] += 1
            remaining -= len(piece)
            if len(piece) < len(part):
                truncated = True
                break

        text = "".join(rendered)
        if truncated:
            text = text.rstrip() + "\n[Контекст обрезан по лимиту]"
        token_estimate = min(max_tokens, (len(text) + 3) // 4)

        if visible_ids:
            try:
                if deadline is None:
                    await record_recall(
                        self.graphiti,
                        user_id=self.user_id,
                        query=query,
                        object_uuids=visible_ids,
                    )
                else:
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise TimeoutError("recall telemetry exceeded the retrieval budget")
                    await asyncio.wait_for(
                        record_recall(
                            self.graphiti,
                            user_id=self.user_id,
                            query=query,
                            object_uuids=visible_ids,
                        ),
                        timeout=remaining,
                    )
            except Exception as exc:  # telemetry must never break retrieval
                logger.warning("Recall telemetry failed closed from answer path: %s", type(exc).__name__)

        return ContextResult(
            text=text,
            token_estimate=token_estimate,
            sources=sources,
            source_ids=visible_ids,
            failed_scopes=[_field_text(s, cap=512) for s in _bounded_bucket(result.failed_scopes)],
        )
