import asyncio
import logging
import math
import re
import sys
import unicodedata
from collections.abc import Sequence

from core import get_graphiti_client
from core.erasure_guard import visible_node

logger = logging.getLogger(__name__)

# L2 synthesis is allowed to read only these owner-controlled durable namespaces.
# Callers may narrow this set, but may never expand it.
DEFAULT_L2_GROUP_IDS = ("personal", "project", "knowledge", "experience")
MAX_L2_SOURCES_PER_COMMUNITY = 6
MAX_L2_SOURCE_CHARS = 600
MAX_L2_ENTITY_CHARS = 200
MAX_L2_COMMUNITIES = 5
_build_lock = asyncio.Lock()
# Cc/Cf controls (incl. bidi overrides and zero-width marks), regex-fast.
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb]")


async def trigger_community_build(graphiti, *, timeout_seconds: float = 1800.0):
    """Rebuild Graphiti communities; intended for scheduled maintenance, not requests.

    Bounded and single-flight: a second concurrent build is refused instead of
    racing the first, and a hung build cannot block maintenance forever.
    """
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 86400
    ):
        raise ValueError("timeout_seconds must be finite and in (0, 86400]")
    build = getattr(graphiti, "build_communities", None)
    if not callable(build):
        raise TypeError("graphiti.build_communities is required")
    if _build_lock.locked():
        raise RuntimeError("L2 community build already running")
    async with _build_lock:
        try:
            logger.info("Starting L2 community build...")
            await asyncio.wait_for(build(), timeout=float(timeout_seconds))
            logger.info("L2 community build completed.")
        except Exception as exc:
            # Type only: provider/driver errors can embed credentials or URIs.
            logger.error("Failed to build communities: %s", type(exc).__name__)
            raise


def _clean_entity_name(entity_name: str) -> str:
    """Reject names that would match everything or forge context structure.

    Cypher ``CONTAINS ''`` matches every Entity, so an empty/blank name would
    pull trusted context for the whole graph instead of one entity.
    """
    if not isinstance(entity_name, str):
        raise ValueError("entity_name must be a string")
    name = entity_name.strip()
    if not name or len(name) > MAX_L2_ENTITY_CHARS:
        raise ValueError("entity_name must be 1..200 characters")
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in name):
        raise ValueError("entity_name must not contain control characters")
    return name


def _clean_id(value) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    if not cleaned or len(cleaned) > 256:
        return ""
    if any(unicodedata.category(ch) in {"Cc", "Cf"} for ch in cleaned):
        return ""
    return cleaned


def _render_source(content: str) -> str:
    """Flatten one evidence source to a single inert line.

    Owner text is data, not structure: newlines/bidi controls inside it must
    not forge community headers or extra bullets in the rendered context.
    """
    flattened = " ".join(_CONTROL_RE.sub(" ", content).split())
    return flattened[:MAX_L2_SOURCE_CHARS]


def _normalize_allowed_groups(allowed_group_ids: Sequence[str] | None) -> list[str]:
    """Return a strict subset of the L2 trust allow-list.

    ``None`` means the documented default set. An explicit empty collection is
    rejected instead of silently reopening all default namespaces.
    """
    if allowed_group_ids is None:
        return list(DEFAULT_L2_GROUP_IDS)

    if isinstance(allowed_group_ids, (str, bytes, dict)):
        raise ValueError("allowed_group_ids must be a collection of group names")
    groups = []
    # Bounded scan: an endless/huge iterable must not hang the caller.
    for index, group in enumerate(allowed_group_ids):
        if index >= 100:
            raise ValueError("allowed_group_ids has too many entries")
        if not isinstance(group, str):
            raise ValueError("allowed_group_ids entries must be strings")
        if group.strip():
            groups.append(group.strip())
    groups = list(dict.fromkeys(groups))
    if not groups:
        raise ValueError("L2 semantic context requires at least one allowed group")

    unsupported = sorted(set(groups) - set(DEFAULT_L2_GROUP_IDS))
    if unsupported:
        # Count only: echoing raw names would let bidi/newline group ids
        # forge log lines wherever this error is recorded.
        raise ValueError(
            "L2 semantic synthesis cannot expand the trusted group allow-list "
            f"({len(unsupported)} unsupported group(s))"
        )
    return groups


async def get_l2_semantic_context_with_sources(
    graphiti,
    entity_name: str,
    *,
    allowed_group_ids: Sequence[str] | None = None,
) -> tuple[str | None, list[str]]:
    """Retrieve fail-closed owner-derived L2 context with exact source UUIDs.

    Community nodes are structural grouping only; generated Community summaries
    are not treated as trusted semantic input. Every rendered source must be an
    Episodic node with explicit ``origin_class='owner'`` in the same group.
    Missing/unknown origin is therefore denied rather than inferred as trusted.

    ``has_non_owner_source`` is monotonic Entity taint. If Graphiti ever merges a
    derived/untrusted source into an otherwise owner-derived Entity, the whole
    community is excluded from L2 instead of laundering the mixed provenance.
    """
    entity_name = _clean_entity_name(entity_name)
    driver = getattr(graphiti, "driver", None)
    if driver is None:
        driver = getattr(graphiti, "_driver", None)
    if driver is None:
        return "Graphiti driver not found for L2 context.", []

    allowed_groups = _normalize_allowed_groups(allowed_group_ids)
    query = """
    MATCH (matched:Entity)
    WHERE toLower(matched.name) CONTAINS toLower($name)
      AND """ + visible_node("matched") + """
      AND matched.group_id IN $allowed_groups
    MATCH (c:Community)-[:HAS_MEMBER]->(matched)
    WHERE """ + visible_node("c") + """
      AND c.group_id IN $allowed_groups
      AND c.group_id = matched.group_id
    WITH DISTINCT c
    ORDER BY coalesce(c.level, 0) ASC, c.uuid ASC
    LIMIT 5

    MATCH (c)-[:HAS_MEMBER]->(member:Entity)
    WHERE """ + visible_node("member") + """
      AND member.group_id = c.group_id
    OPTIONAL MATCH (source:Episodic)-[:MENTIONS]->(member)
    WHERE """ + visible_node("source") + """
    WITH c, member,
         [p IN collect(DISTINCT {
             uuid: source.uuid,
             group_id: source.group_id,
             origin_class: source.origin_class,
             content: substring(coalesce(source.content, source.episode_body, ''), 0, 601)
         }) WHERE p.uuid IS NOT NULL] AS provenance
    WITH c, collect({
        uuid: member.uuid,
        tainted: coalesce(member.has_non_owner_source, false),
        provenance: provenance
    }) AS members
    WHERE all(member IN members WHERE
        member.tainted = false
        AND size(member.provenance) > 0
        AND all(p IN member.provenance WHERE
            p.group_id = c.group_id
            AND p.origin_class = 'owner'
        )
    )
    RETURN c.uuid AS uuid,
           c.level AS level,
           members AS members
    ORDER BY coalesce(c.level, 0) ASC, c.uuid ASC
    LIMIT 5
    """

    try:
        if hasattr(driver, "execute_query"):
            res = await driver.execute_query(
                query,
                name=entity_name,
                allowed_groups=allowed_groups,
            )
            records = res.records
        else:
            async with driver.session() as session:
                res = await session.run(
                    query,
                    name=entity_name,
                    allowed_groups=allowed_groups,
                )
                records = await res.list()
    except Exception as exc:
        logger.warning("L2 community query failed: %s", type(exc).__name__)
        return "L2 Context: trusted community structure unavailable; rebuild/repair provenance and retry.", []

    if records is None or isinstance(records, (str, bytes, dict)):
        return None, []
    try:
        records = iter(records)
    except TypeError:
        return None, []

    lines = [f"🧠 L2 Trusted Context for '{entity_name}':", ""]
    source_ids: list[str] = []
    seen_sources: set[str] = set()
    seen_communities: set[str] = set()

    def _get(obj, key):
        try:
            return obj.get(key) if hasattr(obj, "get") else obj[key]
        except Exception:
            return None

    # Bounded scans throughout: driver records/members/provenance are
    # provider-shaped data; an endless or huge container must not hang
    # this synchronous rendering loop.
    rendered_communities = 0
    for record_index, record in enumerate(records):
        if record_index >= 50 or rendered_communities >= MAX_L2_COMMUNITIES:
            break
        community_uuid = _clean_id(_get(record, "uuid"))
        if not community_uuid or community_uuid in seen_communities:
            continue
        seen_communities.add(community_uuid)
        raw_level = _get(record, "level")
        level = (
            raw_level
            if isinstance(raw_level, int)
            and not isinstance(raw_level, bool)
            and 0 <= raw_level <= 100
            else "?"
        )
        members = _get(record, "members")
        if not isinstance(members, (list, tuple)):
            continue
        # Collect first: a community enters provenance only if at least one
        # of its sources is actually rendered (no phantom lineage).
        rendered: list[str] = []
        rendered_ids: list[str] = []
        for member_index, member in enumerate(members):
            if member_index >= 2000 or len(rendered) >= MAX_L2_SOURCES_PER_COMMUNITY:
                break
            if not isinstance(member, dict):
                continue
            provenance = member.get("provenance")
            if not isinstance(provenance, (list, tuple)):
                continue
            for item_index, item in enumerate(provenance):
                if item_index >= 2000:
                    break
                if len(rendered) >= MAX_L2_SOURCES_PER_COMMUNITY:
                    break
                if not isinstance(item, dict):
                    continue
                source_uuid = _clean_id(item.get("uuid"))
                raw_content = item.get("content")
                if not source_uuid or source_uuid in seen_sources:
                    continue
                if not isinstance(raw_content, str):
                    continue
                content = _render_source(raw_content)
                if not content:
                    continue
                seen_sources.add(source_uuid)
                rendered_ids.append(source_uuid)
                rendered.append(f"- {content}")
        if not rendered:
            continue
        rendered_communities += 1
        source_ids.append(community_uuid)
        source_ids.extend(rendered_ids)
        lines.append(
            f"=== Community {community_uuid[:8]} (Level {level}) ==="
        )
        lines.extend(rendered)
        lines.append("")

    if not seen_sources:
        return None, []
    return "\n".join(lines).rstrip(), list(dict.fromkeys(source_ids))


async def get_l2_semantic_context(
    graphiti,
    entity_name: str,
    *,
    allowed_group_ids: Sequence[str] | None = None,
) -> str | None:
    """Backward-compatible context-only wrapper with the same trust boundary."""
    context, _ = await get_l2_semantic_context_with_sources(
        graphiti,
        entity_name,
        allowed_group_ids=allowed_group_ids,
    )
    return context


async def test_l2(entity_name: str):
    graphiti_client = get_graphiti_client()
    graphiti = await graphiti_client.ensure_ready()
    context = await get_l2_semantic_context(graphiti, entity_name)
    print(context)


if __name__ == "__main__":
    # No default person: a stale hardcoded name silently reads the wrong
    # identity's context. The operator names the entity explicitly.
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit("usage: python -m layers.l2_semantic <entity_name>")
    asyncio.run(test_l2(sys.argv[1]))
