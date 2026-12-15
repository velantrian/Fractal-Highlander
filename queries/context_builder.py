from typing import Optional, Dict, Any, Tuple
from datetime import date, datetime, timedelta, timezone
import itertools
import re
import unicodedata
import logging

# Import filters for robust temporal retrieval
from graphiti_core.search.search_filters import SearchFilters, DateFilter, ComparisonOperator
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
from core.erasure_guard import visible_node

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_GROUP_IDS = ("personal", "project", "knowledge", "experience")

# Hard bounds: memory content is untrusted data. One node must not be able to
# blow up the agent context or forge extra fact lines with embedded newlines.
_MAX_ENTITY_CHARS = 500
_MAX_NODE_TEXT_CHARS = 240
_MAX_REL_CHARS = 80
_MAX_CONTEXT_CHARS = 12_000
_MAX_EDGES_SCANNED = 500
_MAX_RECORDS_SCANNED = 1_000
# Only a bounded head is ever cleaned: a 20M-char stored summary must not
# cost seconds of per-character category checks to yield 240 chars.
_MAX_TEXT_SCAN_CHARS = 65_536
_MAX_ENTITY_INPUT_CHARS = 10_000
# Clock skew allowance for valid_at; a fact valid next year is not current.
_VALID_AT_SKEW = timedelta(days=1)

_REL_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_ -]*")


def _one_line(val: Any, cap: int) -> Optional[str]:
    """Collapse any value to a single bounded line, or None when empty.

    Newlines/control characters become spaces so stored memory text cannot
    forge additional ``- fact`` lines in the rendered context.
    """
    if not isinstance(val, str):
        # Never coerce: a dict/list/number summary is corrupt data, and
        # str() of it would render invented structure as a memory fact.
        return None
    if type(val) is not str:
        # A hostile str subclass can lie about len/iteration; rebuild a
        # plain str through the unbound encoder before trusting either.
        try:
            val = str.encode(val, "utf-8", "surrogatepass").decode(
                "utf-8", "surrogatepass"
            )
        except Exception:
            return None
    # Drop format/control/surrogate characters (bidi overrides, zero-width)
    # so stored text cannot visually spoof the rendered fact or header.
    # Bounded head only: text hiding behind >64k of whitespace/invisibles
    # is corrupt data, honestly dropped instead of scanned whole.
    cleaned = "".join(
        ch
        for ch in val[:_MAX_TEXT_SCAN_CHARS]
        if unicodedata.category(ch) not in {"Cf", "Cc", "Cs", "Zl", "Zp"}
        or ch in "\t\n\r"
    )
    s = " ".join(cleaned.split())
    if not s or s.lower() == "unknown":
        return None
    if len(s) > cap:
        s = s[:cap].rstrip() + "..."
    return s


def _is_deleted(val: Any) -> bool:
    """Fail closed: only a clearly-false flag means visible.

    ``deleted=1``, ``deleted="evt"`` or any other corrupt truthy value is
    not proof of visibility; erased memory must not render on a guess.
    """
    if val is None or val is False:
        return False
    if isinstance(val, bool):
        return True
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() not in {"", "false", "0", "no"}
    return True


def _quarantine_blocks(val: Any) -> bool:
    """Any non-empty quarantine marker blocks, whatever its shape."""
    if val is None or val is False:
        return False
    if isinstance(val, (list, tuple, set, frozenset, dict, str, bytes)):
        return len(val) > 0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return val != 0
    return True


def _context_group_ids() -> Optional[Tuple[str, ...]]:
    """Canonical namespaces from config, not hardcoded literals.

    A deployment that renames its groups must search its own namespaces;
    searching the literal defaults would read foreign/empty memory.
    Invalid config fails closed (None) instead of guessing defaults.
    """
    try:
        from core.config import get_config

        memory = get_config().memory
        ids = (
            memory.personal_group_id,
            memory.project_group_id,
            memory.knowledge_group_id,
            memory.experience_group_id,
        )
    except Exception:
        return None
    cleaned = tuple(_clean_id(group_id) for group_id in ids)
    if any(group_id is None for group_id in cleaned):
        return None
    if len(set(cleaned)) != len(cleaned):
        return None
    return cleaned  # type: ignore[return-value]


def _valid_at_is_current(val: Any) -> bool:
    """A future-dated or unparseable valid_at is not a current fact."""
    if val is None:
        return True
    native = getattr(val, "to_native", None)
    if callable(native):
        try:
            val = native()
        except Exception:
            return False
    if isinstance(val, str):
        text = val.strip()
        if not text or len(text) > 64:
            return False
        try:
            val = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return False
    if isinstance(val, datetime):
        moment = val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    elif isinstance(val, date):
        moment = datetime(val.year, val.month, val.day, tzinfo=timezone.utc)
    else:
        return False
    return moment <= datetime.now(timezone.utc) + _VALID_AT_SKEW


def _clean_id(val: Any) -> Optional[str]:
    """Exact identifier only: padded/look-alike uuids are a different id."""
    if not isinstance(val, str) or not val or len(val) > 256:
        return None
    if val != val.strip() or any(
        unicodedata.category(ch) in {"Cf", "Cc", "Cs", "Zl", "Zp", "Zs"} for ch in val
    ):
        return None
    return val


def _edge_is_current(edge: Any, group_ids: Tuple[str, ...]) -> bool:
    """A search hit is not proof the relation is current/trusted.

    The search filter already asks for invalid_at IS NULL inside the
    canonical groups; a stale/corrupt result object must not resurrect
    an expired, deleted, quarantined or foreign-namespace relation.
    A missing group_id is not canonical either: scoped search results
    always carry one, so its absence means corrupt/foreign data.
    """
    if getattr(edge, "group_id", None) not in group_ids:
        return False
    if _is_deleted(getattr(edge, "deleted", None)):
        return False
    if _is_deleted(getattr(edge, "erasure_quarantined", None)):
        return False
    if _quarantine_blocks(getattr(edge, "erasure_quarantine", None)):
        return False
    for attr in ("invalid_at", "expired_at"):
        if getattr(edge, attr, None) is not None:
            return False
    return _valid_at_is_current(getattr(edge, "valid_at", None))


async def build_agent_context(graphiti, entity_name: str, context_size: str = "full") -> Optional[str]:
    """
    Build context window for LLM agent using optimized bulk fetching.

    Retrieval is intentionally bounded to the canonical trusted namespaces.
    Imported/untrusted namespaces are not searched by this operator path.

    context_size: "minimal" (5 nodes) | "medium" (15 nodes) | "full" (50 nodes)
    Invalid entity/context_size values fail closed to None / the medium size
    instead of crashing or searching for a coerced garbage query.
    """

    if not isinstance(entity_name, str) or not entity_name.strip():
        logger.error("build_agent_context: entity_name must be a non-empty string")
        return None
    if type(entity_name) is str and len(entity_name) > _MAX_ENTITY_INPUT_CHARS:
        logger.error("build_agent_context: entity_name too long")
        return None
    entity = _one_line(entity_name, _MAX_ENTITY_CHARS)
    if not entity:
        return None

    group_ids = _context_group_ids()
    if group_ids is None:
        logger.error("build_agent_context: canonical group ids unavailable")
        return None

    size_map = {
        "minimal": 5,
        "medium": 15,
        "full": 50,
    }
    size_key = context_size.strip().lower() if isinstance(context_size, str) else ""
    limit = size_map.get(size_key, 15)

    try:
        search_filter = SearchFilters(
            invalid_at=[[DateFilter(date=None, comparison_operator=ComparisonOperator.is_null)]]
        )
        search_result = await graphiti.search_(
            query=entity,
            config=COMBINED_HYBRID_SEARCH_RRF,
            search_filter=search_filter,
            group_ids=list(group_ids),
        )
        raw_edges = getattr(search_result, "edges", None) if search_result else None
        if raw_edges is None or isinstance(raw_edges, (str, bytes, dict)):
            return None
        # islice, not list()[:n]: a corrupt/huge iterable must not be
        # materialised whole before the cap applies.
        edges = list(itertools.islice(iter(raw_edges), _MAX_EDGES_SCANNED))
    except Exception as e:
        logger.error("Error searching graphiti for context: %s", type(e).__name__)
        return None

    if not edges:
        return None

    # Filter BEFORE the limit: foreign/expired/duplicate hits at the top
    # of the ranking must not starve valid facts out of a small context.
    # Only non-empty string UUIDs are usable; anything else from a corrupt
    # search result drops that edge instead of crashing the whole build.
    uuids = set()
    valid_edges = []
    seen_edge_keys = set()
    for edge in edges:
        if len(valid_edges) >= limit:
            break
        src_uuid = _clean_id(getattr(edge, "source_node_uuid", None))
        tgt_uuid = _clean_id(getattr(edge, "target_node_uuid", None))
        if not (src_uuid and tgt_uuid and src_uuid != tgt_uuid):
            continue
        if not _edge_is_current(edge, group_ids):
            continue
        rel_raw = getattr(edge, "relationship_type", "RELATES_TO")
        rel_key = rel_raw if isinstance(rel_raw, str) else ""
        edge_key = (src_uuid, tgt_uuid, rel_key[:_MAX_REL_CHARS])
        if edge_key in seen_edge_keys:
            continue
        seen_edge_keys.add(edge_key)
        uuids.add(src_uuid)
        uuids.add(tgt_uuid)
        valid_edges.append(edge)

    if not uuids:
        return None

    driver = getattr(graphiti, "driver", None) or getattr(graphiti, "_driver", None)
    if not driver:
        logger.error("Graphiti driver not found")
        return None

    node_map: Dict[str, Dict[str, Any]] = {}

    fetch_query = """
    MATCH (n)
    WHERE n.uuid IN $uuids
      AND n.group_id IN $group_ids
      AND """ + visible_node("n") + """
    RETURN n.uuid as uuid,
           labels(n) as labels,
           n.name as name,
           n.summary as summary,
           n.content as content,
           n.episode_body as episode_body,
           n.deleted as deleted,
           n.erasure_quarantined as erasure_quarantined,
           n.erasure_quarantine as erasure_quarantine,
           n.group_id as group_id
    """

    try:
        if hasattr(driver, "execute_query"):
            res = await driver.execute_query(
                fetch_query, uuids=sorted(uuids), group_ids=list(group_ids)
            )
            records = res.records
        else:
            async with driver.session() as session:
                res = await session.run(
                    fetch_query,
                    uuids=sorted(uuids),
                    group_ids=list(group_ids),
                )
                records = await res.list()

        if records is None or isinstance(records, (str, bytes, dict)):
            return None
        conflicted = set()
        for record in itertools.islice(iter(records), _MAX_RECORDS_SCANNED):
            try:
                uuid = _clean_id(record["uuid"])
                if not uuid or uuid not in uuids:
                    continue
                if uuid in node_map or uuid in conflicted:
                    # Duplicate rows for one uuid are an identity conflict:
                    # neither copy may speak for the node.
                    conflicted.add(uuid)
                    node_map.pop(uuid, None)
                    continue
                # The query filters by group; re-check in Python so a
                # foreign-namespace row can never enter via a stale driver.
                # A missing group is not canonical: the scoped query
                # always returns one, so absence means corrupt data.
                try:
                    group_id = record["group_id"]
                except Exception:
                    group_id = None
                if group_id not in group_ids:
                    continue
                labels = record["labels"]
                if not isinstance(labels, (list, tuple)):
                    labels = []

                def _field(key: str) -> Any:
                    try:
                        return record[key]
                    except Exception:
                        return None

                node_map[uuid] = {
                    "uuid": uuid,
                    "labels": [
                        label
                        for label in itertools.islice(iter(labels), 32)
                        if isinstance(label, str)
                    ],
                    "name": record["name"],
                    "summary": record["summary"],
                    "content": record["content"],
                    "episode_body": record["episode_body"],
                    "deleted": record["deleted"],
                    "erasure_quarantined": _field("erasure_quarantined"),
                    "erasure_quarantine": _field("erasure_quarantine"),
                }
            except Exception:
                # One corrupt record must not sink the whole context.
                continue
    except Exception as e:
        logger.error("Error bulk fetching nodes: %s", type(e).__name__)
        return None

    def is_hashy(val: str) -> bool:
        return bool(val and re.fullmatch(r"[0-9a-fA-F-]{8,}", val))

    def get_node_text(node_data: Dict[str, Any]) -> str:
        if not node_data:
            return "unknown"
        labels = node_data.get("labels") or []
        label = labels[0] if labels else ""
        if label == "Episodic":
            for attr in ("summary", "content", "episode_body"):
                val = _one_line(node_data.get(attr), _MAX_NODE_TEXT_CHARS)
                if val:
                    return val
        # source_description is provenance, not identity: rendering it as
        # the node would present "imported from X" as who/what it is.
        for attr in ("summary", "name"):
            val = _one_line(node_data.get(attr), _MAX_NODE_TEXT_CHARS)
            if not val:
                continue
            if attr == "name" and is_hashy(val):
                continue
            return val
        return node_data.get("uuid", "unknown")

    facts = []
    seen_facts = set()
    for edge in valid_edges[:limit]:
        src_uuid = getattr(edge, "source_node_uuid", None)
        tgt_uuid = getattr(edge, "target_node_uuid", None)
        rel_raw = getattr(edge, "relationship_type", "RELATES_TO")
        rel = _one_line(rel_raw, _MAX_REL_CHARS) if isinstance(rel_raw, str) else None
        if not rel or not _REL_RE.fullmatch(rel):
            rel = "RELATES_TO"

        src_node = node_map.get(src_uuid)
        tgt_node = node_map.get(tgt_uuid)
        if not src_node or not tgt_node:
            continue
        if _is_deleted(src_node.get("deleted")) or _is_deleted(tgt_node.get("deleted")):
            continue
        if _is_deleted(src_node.get("erasure_quarantined")) or _is_deleted(
            tgt_node.get("erasure_quarantined")
        ):
            continue
        if _quarantine_blocks(src_node.get("erasure_quarantine")) or _quarantine_blocks(
            tgt_node.get("erasure_quarantine")
        ):
            continue

        src_txt = get_node_text(src_node)
        tgt_txt = get_node_text(tgt_node)
        if is_hashy(src_txt) and is_hashy(tgt_txt):
            continue

        fact_str = f"- {src_txt} {rel} {tgt_txt}"
        if fact_str not in seen_facts:
            facts.append(fact_str)
            seen_facts.add(fact_str)

    if not facts:
        return None

    context = f"You have the following context about '{entity}':\n\n"
    context += "\n".join(facts)
    if len(context) > _MAX_CONTEXT_CHARS:
        context = context[:_MAX_CONTEXT_CHARS].rstrip() + "\n..."
    return context
