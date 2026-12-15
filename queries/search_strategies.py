import asyncio
import unicodedata
from datetime import datetime, timezone

from core import get_config, get_graphiti_client
from core.text_utils import is_mixed_script_identifier

_SEARCH_TIMEOUT_SECONDS = 30.0
_MAX_RAW_CHARS = 4096
_MAX_GROUP_ID_CHARS = 512


def _plain_str(value, *, max_len=_MAX_RAW_CHARS):
    """Rebuild a str from stored characters, without subclass hooks.

    A str subclass can lie in __getitem__/strip/split (forged clean id,
    invented report lines, a 10M-char shell from a 1-char value); length
    and slicing go through the base class, oversized values are refused
    before any copy.
    """
    if not isinstance(value, str):
        return None
    if str.__len__(value) > max_len:
        return None
    return str.__getitem__(value, slice(None))


def _clean_group_id(value):
    """One canonical namespace id, or None: never a look-alike partition."""
    plain = _plain_str(value, max_len=_MAX_GROUP_ID_CHARS)
    if plain is None:
        return None
    if plain != plain.strip() or not plain:
        return None
    # NFD/fullwidth twins must not mint a parallel namespace beside the
    # stored one; refuse rather than canonicalise onto another scope.
    if unicodedata.normalize("NFKC", plain) != plain:
        return None
    if any(unicodedata.category(ch).startswith("C")
           or unicodedata.category(ch) in ("Zl", "Zp")
           or ch.isspace() for ch in plain):
        return None
    if is_mixed_script_identifier(plain):
        return None
    return plain

try:
    from graphiti_core.search.search_config_recipes import EDGE_HYBRID_SEARCH_RRF
    from graphiti_core.search.search_filters import (
        ComparisonOperator,
        DateFilter,
        SearchFilters,
    )
except ImportError:  # pragma: no cover - graphiti_core is a hard dependency live
    EDGE_HYBRID_SEARCH_RRF = None
    ComparisonOperator = DateFilter = SearchFilters = None


def _one_line(value, *, max_len: int = 200) -> str:
    """Inert single-line rendering: stored ids/types must not forge report lines."""
    plain = _plain_str(value)
    if plain is None or not plain.strip():
        return "?"
    cleaned = "".join(
        " " if unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
        or "\ufe00" <= ch <= "\ufe0f"  # variation selectors: invisible twins
        or "\U000e0100" <= ch <= "\U000e01ef" else ch
        for ch in plain.strip())
    return " ".join(cleaned.split())[:max_len] or "?"


def _safe_attr(edge, name):
    try:
        return getattr(edge, name, None)
    except Exception:
        # A stored/foreign object's property must not crash the report
        # (or smuggle a forged line through its exception message).
        return None


def format_edge(edge) -> str:
    return (f"  • {_one_line(_safe_attr(edge, 'source_node_uuid'))} "
            f"-{_one_line(_safe_attr(edge, 'relationship_type'), max_len=100)}-> "
            f"{_one_line(_safe_attr(edge, 'target_node_uuid'))}")


def _edge_list(edges) -> list:
    """Bounded plain snapshot: a list subclass must not invent edges."""
    if isinstance(edges, list):
        return list.__getitem__(edges, slice(0, 1000))
    if isinstance(edges, tuple):
        return list(tuple.__getitem__(edges, slice(0, 1000)))
    return []


def _canonical_group_ids() -> list[str]:
    """The four canonical namespaces, from config (never an unscoped search).

    An unscoped ``graphiti.search`` walks every group in the graph, so a
    diagnostic demo would print edges from namespaces it was never asked
    about. Resolve the same ids ingest writes to, de-duplicated in order.
    """
    memory = get_config().memory
    ids = []
    for raw in (memory.personal_group_id, memory.project_group_id,
                memory.knowledge_group_id, memory.experience_group_id):
        clean = _clean_group_id(raw)
        if clean is not None and clean not in ids:
            ids.append(clean)
    if not ids:
        # An empty group list would make the search unscoped (every
        # namespace); refuse instead of printing foreign edges.
        raise ValueError("no valid canonical group ids configured")
    return ids


def _current_filter():
    """Only currently-valid edges: invalidated facts are not current facts."""
    if SearchFilters is None:
        return None
    return SearchFilters(
        invalid_at=[[DateFilter(date=None,
                                 comparison_operator=ComparisonOperator.is_null)]]
    )


def _current_edges(edges, group_ids) -> list:
    """Post-filter defence: drop foreign-group / invalidated / expired edges
    even if a driver ignored group_ids or the temporal filter."""
    # Exact plain container of exact plain ids: a bare string would
    # split into one-letter scopes, an EqStr group_id with a forged
    # __hash__/__eq__ would walk into a foreign namespace.
    if type(group_ids) not in (list, tuple):
        return []
    allowed = {clean for clean in
               (_clean_group_id(g) for g in _edge_list(group_ids))
               if clean is not None}
    if not allowed:
        return []
    now = datetime.now(timezone.utc)
    kept = []
    for edge in _edge_list(edges):
        group = _clean_group_id(_safe_attr(edge, "group_id"))
        if group is None or group not in allowed:
            continue
        if _safe_attr(edge, "invalid_at") is not None:
            continue
        if _safe_attr(edge, "expired_at") is not None:
            continue
        if not _already_valid(_safe_attr(edge, "valid_at"), now):
            continue
        kept.append(edge)
    return kept


def _already_valid(valid_at, now) -> bool:
    """A fact that only becomes valid in the future is not a current fact.

    Unparseable non-empty valid_at fails closed: currency cannot be
    proven, so the edge is not presented as current.
    """
    if valid_at is None:
        return True
    moment = None
    if type(valid_at) is datetime:
        moment = valid_at
    elif isinstance(valid_at, str):
        plain = _plain_str(valid_at, max_len=64)
        if plain is None:
            return False
        try:
            moment = datetime.fromisoformat(plain.replace("Z", "+00:00"))
        except ValueError:
            return False
    else:
        return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment <= now


async def test_search_strategies():
    graphiti_client = get_graphiti_client()
    # Bounded wait: a hung driver must not hang the diagnostic forever
    # (fast answer first; background verification gets its own budget).
    graphiti = await asyncio.wait_for(
        graphiti_client.ensure_ready(), timeout=_SEARCH_TIMEOUT_SECONDS)
    group_ids = _canonical_group_ids()
    current = _current_filter()

    print("🔍 STRATEGY 1: Keyword Search")
    edges = _current_edges(
        await asyncio.wait_for(
            graphiti.search("Neo4j database", group_ids=group_ids,
                            num_results=5, search_filter=current),
            timeout=_SEARCH_TIMEOUT_SECONDS),
        group_ids)
    print(f"Found {len(edges)} relationships:")
    for edge in edges:
        print(format_edge(edge))

    print("\n🔍 STRATEGY 2: Hybrid Search")
    # graphiti.search() has no search_recipe parameter (passing one raised
    # TypeError live, and the old recipe was a *node* recipe anyway); the
    # hybrid edge recipe belongs to search_(), whose result carries .edges.
    if EDGE_HYBRID_SEARCH_RRF is not None:
        results = await asyncio.wait_for(
            graphiti.search_(
                "What is the main technology in Fractal Memory?",
                config=EDGE_HYBRID_SEARCH_RRF, group_ids=group_ids,
                search_filter=current),
            timeout=_SEARCH_TIMEOUT_SECONDS)
        edges = _current_edges(_safe_attr(results, "edges"), group_ids)[:10]
    else:
        edges = _current_edges(
            await asyncio.wait_for(
                graphiti.search(
                    "What is the main technology in Fractal Memory?",
                    group_ids=group_ids, num_results=10,
                    search_filter=current),
                timeout=_SEARCH_TIMEOUT_SECONDS),
            group_ids)
    print(f"Found {len(edges)} relationships:")
    for edge in edges:
        print(format_edge(edge))

    print("\n🔍 STRATEGY 3: Relationship Search")
    edges = _current_edges(
        await asyncio.wait_for(
            graphiti.search("Who works on the project?",
                            group_ids=group_ids, num_results=10,
                            search_filter=current),
            timeout=_SEARCH_TIMEOUT_SECONDS),
        group_ids)
    print(f"Found {len(edges)} relationships:")
    for edge in edges:
        print(format_edge(edge))

    print("\n🔍 STRATEGY 4: Recent Context (Last 24h)")
    recent_edges = _current_edges(
        await asyncio.wait_for(
            graphiti.search("Recent activity", group_ids=group_ids,
                            num_results=5, search_filter=current),
            timeout=_SEARCH_TIMEOUT_SECONDS),
        group_ids)
    print(f"Recent relationships: {len(recent_edges)}")


if __name__ == "__main__":
    asyncio.run(test_search_strategies())

