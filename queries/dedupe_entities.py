#!/usr/bin/env python3
"""Namespace-safe Entity deduplication utility.

Entities are grouped only when both normalized name and group_id match.
Dry-run is the default; mutation requires explicit --apply, and apply is
currently disabled pending a provenance-safe merge review. The mutation
helper therefore also refuses to run unless a caller passes
``allow_mutation=True`` explicitly, so importing this module cannot be
used to bypass the disabled apply path by accident.
"""

import asyncio
import logging
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List

from core.graphiti_client import get_graphiti_client
from core.text_utils import is_mixed_script_identifier, normalize_entity_name

logger = logging.getLogger(__name__)


def _clean(value, *, max_len: int = 512) -> str | None:
    """Clean single-line id/label or None (dirty records are skipped, never merged)."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if (not cleaned or len(cleaned) > max_len
            or any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in cleaned)):
        return None
    return cleaned


MAX_ENTITIES = 200_000
MAX_LABEL_CHARS = 512
MAX_NORMALIZED_CHARS = 1000
MAX_TAGS = 1000
MAX_SUMMARY_CHARS = 200_000

APPLY_DISABLED_MESSAGE = (
    "entity deduplication apply is disabled pending provenance-safe merge review"
)


def _clean_label(value, field: str, max_chars: int = MAX_LABEL_CHARS) -> str:
    """Return an exact label, rejecting blanks and invisible characters.

    The value is returned unchanged (namespaces and uuids are exact), but a
    blank, overlong, or control/format-bearing label is never a safe merge
    key: ``group_id=None`` or ``""`` would otherwise group entities across
    namespaces into one merge.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) > max_chars:
        raise ValueError(f"{field} exceeds {max_chars} characters")
    # Cs included: a lone-surrogate uuid cannot be encoded or matched
    # honestly, and a Cyrillic/Latin mix mints a look-alike namespace
    # that would group (and merge) apart from the real one.
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs") for ch in value):
        raise ValueError(f"{field} contains control or format characters")
    if field != "normalized_name" and is_mixed_script_identifier(value):
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    return value


def _validated_entity(entity) -> Dict:
    if not isinstance(entity, dict):
        raise ValueError("entity entries must be dicts")
    return {
        "uuid": _clean_label(entity.get("uuid"), "entity uuid"),
        "name": entity.get("name") if isinstance(entity.get("name"), str) else "",
        "normalized_name": _clean_label(
            entity.get("normalized_name"), "normalized_name", MAX_NORMALIZED_CHARS
        ),
        "group_id": _clean_label(entity.get("group_id"), "group_id"),
    }


async def fetch_entities(driver) -> List[Dict]:
    result = await driver.execute_query(
        """
        MATCH (e:Entity)
        WHERE coalesce(e.deleted, false) = false
          AND e.group_id IS NOT NULL
        RETURN e.uuid AS uuid, coalesce(e.name, '') AS name, e.group_id AS group_id
        ORDER BY e.uuid
        """
    )
    records = getattr(result, "records", None)
    if not isinstance(records, (list, tuple)):
        raise ValueError("driver returned malformed records for entity fetch")
    if len(records) > MAX_ENTITIES:
        # Refuse rather than report a truncated namespace as complete.
        raise ValueError(f"entity fetch exceeds {MAX_ENTITIES} records")
    entities = []
    seen_uuids = set()
    skipped = 0
    for record in records:
        try:
            raw_name, raw_uuid, raw_group = record["name"], record["uuid"], record["group_id"]
        except (KeyError, TypeError):
            skipped += 1
            continue
        name = raw_name if isinstance(raw_name, str) else ""
        normalized_name = normalize_entity_name(name)
        if not normalized_name:
            skipped += 1
            continue
        try:
            entity = _validated_entity(
                {
                    "uuid": raw_uuid,
                    "name": name,
                    "normalized_name": normalized_name,
                    "group_id": raw_group,
                }
            )
        except ValueError:
            # A row without a clean uuid/namespace can never be merged
            # safely; exclude it from the report instead of grouping it
            # with unrelated entities under a blank key.
            skipped += 1
            continue
        if entity["uuid"] in seen_uuids:
            skipped += 1
            continue
        seen_uuids.add(entity["uuid"])
        entities.append(entity)
    if skipped:
        logger.warning(
            "fetch_entities skipped %d entities without a usable name/uuid/namespace",
            skipped,
        )
    return entities


async def fetch_entity_relationships(driver, entity_uuid: str) -> Dict[str, List[dict]]:
    entity_uuid = _clean_label(entity_uuid, "entity uuid")
    outgoing = await driver.execute_query(
        """
        MATCH (e:Entity {uuid:$uuid})-[r]->(target)
        RETURN type(r) AS rel_type, target.uuid AS target_uuid
        """,
        uuid=entity_uuid,
    )
    incoming = await driver.execute_query(
        """
        MATCH (source)-[r]->(e:Entity {uuid:$uuid})
        RETURN type(r) AS rel_type, source.uuid AS source_uuid
        """,
        uuid=entity_uuid,
    )
    def _rows(records, key):
        # Keep every row: the merge itself is Cypher-side, so dropping a
        # dirty row here would only make the transferred/dropped/unmoved
        # counts lie. A missing or blank other-end uuid stays None and is
        # counted as unmoved; a present uuid is kept exact for pair checks.
        if not isinstance(records, (list, tuple)):
            raise ValueError("driver returned malformed records for relationships")
        if len(records) > MAX_ENTITIES:
            raise ValueError(f"relationship fetch exceeds {MAX_ENTITIES} records")
        rows = []
        for record in records:
            try:
                rel_type, other = record["rel_type"], record[key]
            except (KeyError, TypeError):
                continue
            rows.append(
                {
                    "rel_type": (
                        rel_type
                        if isinstance(rel_type, str)
                        and _clean(rel_type, max_len=MAX_LABEL_CHARS) is not None
                        else None
                    ),
                    key: (
                        other
                        if isinstance(other, str)
                        and other.strip()
                        and _clean(other, max_len=MAX_LABEL_CHARS) is not None
                        and not is_mixed_script_identifier(other)
                        else None
                    ),
                }
            )
        return rows

    return {
        "outgoing": _rows(outgoing.records, "target_uuid"),
        "incoming": _rows(incoming.records, "source_uuid"),
    }


async def merge_entity_properties(driver, from_uuids: List[str], to_uuid: str) -> None:
    to_uuid = _clean_label(to_uuid, "to_uuid")
    if isinstance(from_uuids, (str, bytes)) or not isinstance(from_uuids, (list, tuple)):
        raise ValueError("from_uuids must be a list of entity uuids")
    if len(from_uuids) > MAX_ENTITIES:
        raise ValueError(f"from_uuids exceeds {MAX_ENTITIES} entries")
    uuids = []
    for entity_uuid in [*from_uuids, to_uuid]:
        cleaned = _clean_label(entity_uuid, "entity uuid")
        if cleaned not in uuids:
            uuids.append(cleaned)

    # One batched read for the whole group instead of one query per entity.
    result = await driver.execute_query(
        """
        UNWIND $uuids AS entity_uuid
        MATCH (e:Entity {uuid: entity_uuid})
        RETURN e.summary AS summary, e.tags AS tags
        """,
        uuids=uuids,
    )
    records = getattr(result, "records", None)
    if not isinstance(records, (list, tuple)):
        raise ValueError("driver returned malformed records for property merge")
    if len(records) > MAX_ENTITIES:
        raise ValueError(f"property merge exceeds {MAX_ENTITIES} records")
    summaries = set()
    summary_chars = 0
    tags = set()
    scanned_tags = 0
    for record in records:
        try:
            summary, raw_tags = record["summary"], record["tags"]
        except (KeyError, TypeError):
            continue
        if isinstance(summary, str) and summary.strip():
            if summary not in summaries:
                summary_chars += len(summary)
                if summary_chars > MAX_SUMMARY_CHARS:
                    raise ValueError(
                        "merged summary is too large; refusing to truncate"
                    )
                summaries.add(summary)
        if isinstance(raw_tags, (list, tuple)):
            scanned_tags += len(raw_tags)
            if scanned_tags > MAX_TAGS * 10:
                raise ValueError(f"merged tags exceed {MAX_TAGS} entries; refusing to truncate")
            for tag in raw_tags:
                cleaned_tag = _clean(tag, max_len=MAX_LABEL_CHARS)
                if cleaned_tag is not None:
                    tags.add(cleaned_tag)
                    if len(tags) > MAX_TAGS:
                        raise ValueError(
                            f"merged tags exceed {MAX_TAGS} entries; refusing to truncate"
                        )

    assignments = []
    params: Dict[str, object] = {"uuid": to_uuid}
    if summaries:
        merged_summary = " | ".join(sorted(summaries))
        if len(merged_summary) > MAX_SUMMARY_CHARS:
            raise ValueError("merged summary is too large; refusing to truncate")
        assignments.append("e.summary=$summary")
        params["summary"] = merged_summary
    if tags:
        assignments.append("e.tags=$tags")
        params["tags"] = sorted(tags)
    if assignments:
        await driver.execute_query(
            f"MATCH (e:Entity {{uuid:$uuid}}) SET {', '.join(assignments)}",
            **params,
        )


async def merge_entity_relationships(driver, from_uuid: str, to_uuid: str) -> None:
    """Move relationships using Neo4j 5.26+ dynamic relationship types.

    Edges between the duplicate and the master, and self-loops on the
    duplicate, become internal to the merged entity: they are deleted
    rather than moved, so no edge is left pointing at the deleted node.
    """
    from_uuid = _clean_label(from_uuid, "from_uuid")
    to_uuid = _clean_label(to_uuid, "to_uuid")
    if from_uuid == to_uuid:
        raise ValueError("cannot merge an entity into itself")
    await driver.execute_query(
        """
        MATCH (from:Entity {uuid:$from_uuid})-[r]->(target)
        WHERE target.uuid <> $to_uuid AND target.uuid <> $from_uuid
        MERGE (to:Entity {uuid:$to_uuid})-[r2:$(type(r))]->(target)
        SET r2 += properties(r)
        DELETE r
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
    )
    await driver.execute_query(
        """
        MATCH (source)-[r]->(from:Entity {uuid:$from_uuid})
        WHERE source.uuid <> $to_uuid AND source.uuid <> $from_uuid
        MERGE (source)-[r2:$(type(r))]->(to:Entity {uuid:$to_uuid})
        SET r2 += properties(r)
        DELETE r
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
    )
    await driver.execute_query(
        """
        MATCH (from:Entity {uuid:$from_uuid})-[r]-(to:Entity {uuid:$to_uuid})
        DELETE r
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
    )
    await driver.execute_query(
        """
        MATCH (from:Entity {uuid:$from_uuid})-[r]->(from)
        DELETE r
        """,
        from_uuid=from_uuid,
    )


async def mark_entity_deleted(driver, uuid: str, merged_into: str) -> None:
    uuid = _clean_label(uuid, "uuid")
    merged_into = _clean_label(merged_into, "merged_into")
    if uuid == merged_into:
        raise ValueError("an entity cannot be merged into itself")
    await driver.execute_query(
        """
        MATCH (e:Entity {uuid:$uuid})
        SET e.deleted=true, e.deleted_at=$deleted_at, e.merged_into=$merged_into
        """,
        uuid=uuid,
        deleted_at=datetime.now(timezone.utc).isoformat(),
        merged_into=merged_into,
    )


def group_entities(entities: List[Dict]) -> dict[tuple[str, str], List[Dict]]:
    """Group by (normalized_name, group_id), refusing ambiguous identity.

    Malformed entries raise instead of grouping under a blank/None key,
    a repeated uuid is counted once, and the same uuid claiming two
    different names/namespaces raises: that is an identity conflict a
    merge must never resolve silently.
    """
    if isinstance(entities, (str, bytes, dict)) or not isinstance(entities, (list, tuple)):
        raise ValueError("entities must be a list of entity dicts")
    if len(entities) > MAX_ENTITIES:
        raise ValueError(f"entities exceeds {MAX_ENTITIES} entries")
    groups: dict[tuple[str, str], List[Dict]] = defaultdict(list)
    seen: Dict[str, tuple[str, str]] = {}
    for raw_entity in entities:
        entity = _validated_entity(raw_entity)
        key = (entity["normalized_name"], entity["group_id"])
        previous_key = seen.get(entity["uuid"])
        if previous_key is not None:
            if previous_key != key:
                raise ValueError(
                    f"entity uuid {entity['uuid']!r} appears under two identities"
                )
            continue
        seen[entity["uuid"]] = key
        groups[key].append(entity)
    return groups


async def deduplicate_entities(
    driver, entities: List[Dict], *, allow_mutation: bool = False
) -> Dict[str, int]:
    if allow_mutation is not True:
        raise RuntimeError(APPLY_DISABLED_MESSAGE)
    groups = group_entities(entities)
    stats = {
        "total_entities": sum(len(group) for group in groups.values()),
        "unique_groups": len(groups),
        "duplicates_found": 0,
        "entities_merged": 0,
        "relationships_transferred": 0,
        "relationships_dropped_internal": 0,
        "relationships_unmoved": 0,
    }

    for (normalized_name, group_id), group in groups.items():
        if len(group) <= 1:
            continue
        stats["duplicates_found"] += len(group) - 1
        master = min(group, key=lambda item: item["uuid"])
        duplicates = [item for item in group if item["uuid"] != master["uuid"]]
        logger.info(
            "Dedup group %r namespace=%s master=%s duplicates=%d",
            normalized_name,
            group_id,
            master["uuid"],
            len(duplicates),
        )
        await merge_entity_properties(
            driver,
            [item["uuid"] for item in duplicates],
            master["uuid"],
        )
        for duplicate in duplicates:
            relationships = await fetch_entity_relationships(driver, duplicate["uuid"])
            pair = {duplicate["uuid"], master["uuid"]}
            for edge in relationships["outgoing"]:
                other = edge["target_uuid"]
                if other in pair:
                    stats["relationships_dropped_internal"] += 1
                elif isinstance(other, str) and other.strip():
                    stats["relationships_transferred"] += 1
                else:
                    # Target has no uuid: the move query cannot match it
                    # (null comparison), so the edge stays unmoved.
                    stats["relationships_unmoved"] += 1
            for edge in relationships["incoming"]:
                other = edge["source_uuid"]
                if other == duplicate["uuid"]:
                    continue  # self-loop already counted on the outgoing side
                if other in pair:
                    stats["relationships_dropped_internal"] += 1
                elif isinstance(other, str) and other.strip():
                    stats["relationships_transferred"] += 1
                else:
                    stats["relationships_unmoved"] += 1
            await merge_entity_relationships(driver, duplicate["uuid"], master["uuid"])
            await mark_entity_deleted(driver, duplicate["uuid"], master["uuid"])
            stats["entities_merged"] += 1
    return stats


async def main(dry_run: bool = True):
    if not isinstance(dry_run, bool):
        raise TypeError("dry_run must be a bool")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    graphiti = await get_graphiti_client().ensure_ready()
    entities = await fetch_entities(graphiti.driver)
    groups = group_entities(entities)
    duplicates_total = sum(len(group) - 1 for group in groups.values() if len(group) > 1)

    logger.info("Entities: %d", len(entities))
    logger.info("Unique (normalized_name, group_id) groups: %d", len(groups))
    logger.info("Potential duplicates: %d", duplicates_total)

    if dry_run:
        logger.info("✅ Dry run complete; no mutations applied. Re-run with --apply to mutate.")
        return

    raise RuntimeError(APPLY_DISABLED_MESSAGE)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Namespace-safe Entity deduplication", allow_abbrev=False)
    parser.add_argument("--apply", action="store_true", help="Apply mutations; default is dry-run")
    args = parser.parse_args()
    asyncio.run(main(dry_run=not args.apply))
