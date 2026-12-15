"""Read-only dry run for legacy ``deleted=true`` flags (variant B). Writes nothing.

For every flagged episode it computes, with the same code the real erasure uses
(core.erasure_scope.compute_area), the affected area that migrating the flag to a
tombstone would produce, and states per reason how many objects would be restricted,
purged or held, in which groups, and which groups stay untouched.

Reason codes:
  LEGACY_FLAG_NOT_MIGRATED     flagged object; hidden itself today, its derived objects are not yet
  AREA_PURE / AREA_MIXED / AREA_EXPOSED / AREA_DERIVED   (after migration) purge / rebuild / screen / owner
  GROUP_WRITE_PAUSE            (after migration) group where new model-assisted writes pause until rebuild
  UNKNOWN_LINEAGE_DERIVED_KIND chat/summary/L3 episodes without recorded lineage; restricted once any
                               tombstone exists, until the owner reviews them (lineage_reviewed=true)
  LINEAGE_GAP                  Graphiti-derived objects lineage cannot reach (entity without MENTIONS, edge
                               without episodes, community without members). NOT restricted by variant B.
                               Their CONTENT IS UNKNOWN: this report never reads it, and an erasure cannot
                               find them, so erased text inside them would not be found. Counting them says
                               nothing about whether they are clean or contaminated
  UNSETTLED_WRITE_ATTEMPT      a write that reached Graphiti (write-attempt marker) and was never committed or
                               settled; harmless today, but once an erasure newer than the attempt exists in its
                               group, model-assisted writes there stay paused until it is settled explicitly
                               (core.settlement.settle_unsettled_write). Counted per group and state
  TOMBSTONE_WITHOUT_SEED       tombstone not created by this code: no area can be computed; its group's
                               derived objects are held until the owner decides

With details=True every reason also lists the objects (uuid, group, label; never content).
"""
from __future__ import annotations

import unicodedata

from core.erasure_guard import blocked_node, unknown_lineage
from core.erasure_scope import _rows, compute_area, seed_from_node

# The report is evidence for an owner decision, so every list it carries is
# bounded and every truncation is stated, never a silent subset. Flagged
# episodes each cost several queries, so their processing is capped too;
# past the cap the scope is honestly incomplete, not zero-and-clean.
MAX_FLAGGED_EPISODES = 10000
MAX_REPORT_ROWS = 1000
_AREA_KEYS = {f"{label}_{cls}" for label in ("entity", "edge", "community")
              for cls in ("pure", "mixed", "exposed")} | {"derived_episode", "exposed_episode"}


def _count(value) -> int:
    """A corrupt count cell must not crash (or inflate) the whole report."""
    return value if type(value) is int and value >= 0 else 0


def _inert_id(value) -> str | None:
    """An exact identifier, or None: never cleaned into a different identity.

    Padded/bidi/zero-width/whitespace-bearing uuids and group ids are
    look-alikes of real ones; counting them as their own group would let
    the report call the real group untouched. Unhashable cells (list/dict
    from a corrupt driver row) must not crash the report either.
    """
    if type(value) is not str or not 1 <= len(value) <= 512:
        return None
    if any(ch.isspace() or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp"}
           for ch in value):
        return None
    return value


def _inert_text(value, cap: int = 128) -> str | None:
    """Bounded single-line label for report rows; None stays None."""
    if value is None:
        return None
    if type(value) is not str:
        return None
    cleaned = "".join(ch for ch in value[: cap * 4]
                      if unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"})
    return cleaned[:cap]


def _groups(values) -> list:
    return sorted({v for v in values if _inert_id(v) is not None})


def _count_rows(rows, fields) -> list:
    """Sanitised aggregate rows: inert labels, honest counts, bounded."""
    out = []
    for row in rows[:MAX_REPORT_ROWS]:
        if not isinstance(row, dict):
            continue
        clean = {f: _inert_text(row.get(f)) for f in fields}
        clean["n"] = _count(row.get("n"))
        out.append(clean)
    return out


def _first_count(rows) -> int | None:
    """Count from a one-row aggregate; no row means unknown, not zero."""
    if not rows or not isinstance(rows[0], dict) or type(rows[0].get("c")) is not int \
            or rows[0]["c"] < 0:
        return None
    return rows[0]["c"]


async def dry_run(graphiti, *, details: bool = False, limit: int = 200) -> dict:
    # limit="5"/2.5 crashed mid-report; limit=-1/True silently truncated
    # details to a lying subset. The report must fail before reading.
    if type(details) is not bool:
        raise TypeError("details must be a bool")
    if type(limit) is not int or not 0 <= limit <= 10000:
        raise ValueError("invalid limit")
    flagged_all = await _rows(graphiti, "MATCH (n) WHERE n.deleted = true "
                                        "RETURN head(labels(n)) AS label, n.group_id AS grp, count(n) AS n")
    flagged_eps = await _rows(graphiti, "MATCH (e:Episodic) WHERE e.deleted = true "
                                        "RETURN e.uuid AS uuid, e.group_id AS grp ORDER BY e.uuid")
    per_episode, area_totals, write_pause, derived_groups = [], {}, set(), set()
    skipped, scope_unknown = [], set()
    # Duplicate uuid rows must not double-count one episode's area; the
    # same uuid under two groups is an identity conflict, so neither copy
    # speaks. Past the processing cap the scope is incomplete, stated.
    flagged_truncated = len(flagged_eps) > MAX_FLAGGED_EPISODES
    _uuid_groups: dict[str, set] = {}
    for _ep in flagged_eps[:MAX_FLAGGED_EPISODES]:
        if isinstance(_ep, dict) and _inert_id(_ep.get("uuid")) and _inert_id(_ep.get("grp")):
            _uuid_groups.setdefault(_ep["uuid"], set()).add(_ep["grp"])
    conflicted = {u for u, gs in _uuid_groups.items() if len(gs) > 1}
    seen: dict[str, str | None] = {}
    duplicates_ignored = 0
    visible_unknown = False
    for ep in flagged_eps[:MAX_FLAGGED_EPISODES]:
        if not isinstance(ep, dict):
            skipped.append({"uuid": None, "group": None, "reason": "IDENTITY_MALFORMED"})
            continue
        uuid, group = _inert_id(ep.get("uuid")), _inert_id(ep.get("grp"))
        if uuid is None or group is None:
            skipped.append({"uuid": _inert_text(ep.get("uuid")), "group": _inert_text(ep.get("grp")),
                            "reason": "IDENTITY_MALFORMED"})
            if group is not None:
                scope_unknown.add(group)
            continue
        if uuid in conflicted:
            if uuid not in seen:
                skipped.append({"uuid": uuid, "group": group, "reason": "IDENTITY_CONFLICT"})
                scope_unknown.update(_uuid_groups[uuid])
                seen[uuid] = None
            continue
        if uuid in seen:
            duplicates_ignored += 1
            continue
        seen[uuid] = group
        try:
            seed = await seed_from_node(graphiti, uuid, flagged_only=True)
        except Exception:
            seed = None
        if seed is None or _inert_id(seed.group_id) != group:
            # Episode vanished/unflagged between the two reads, its seed
            # read failed, or it moved groups: its area is unknown, not
            # zero-and-clean. Report it as skipped (scope_complete=False)
            # and keep its groups out of both touched and untouched —
            # neither claim is proven for them. Other episodes still count.
            reason = "SEED_UNAVAILABLE" if seed is None else "SCOPE_CHANGED"
            skipped.append({"uuid": uuid, "group": group, "reason": reason})
            scope_unknown.add(group)
            if seed is not None and _inert_id(seed.group_id) is not None:
                scope_unknown.add(seed.group_id)
            continue
        try:
            area = await compute_area(graphiti, seed)
        except Exception:
            # One episode's area failure must not destroy the whole
            # report, nor be smoothed into a zero area.
            skipped.append({"uuid": uuid, "group": group, "reason": "AREA_UNAVAILABLE"})
            scope_unknown.add(group)
            continue
        counts = {k: _count(v) for k, v in area.counts().items() if k in _AREA_KEYS}
        entity_ids = sorted(u for u in area.entities if _inert_id(u) is not None)
        edge_ids = sorted(u for u in area.edges if _inert_id(u) is not None)
        derived_ids = sorted(u for u in area.derived if _inert_id(u) is not None)
        if len(entity_ids) != len(area.entities) or len(edge_ids) != len(area.edges) \
                or len(derived_ids) != len(area.derived):
            visible_unknown = True
        incident = 0
        pure = [u for u in entity_ids if area.entities.get(u) == "pure"]
        if pure:
            incident = _first_count(await _rows(
                graphiti, "MATCH (n:Entity)-[r:RELATES_TO]-() WHERE n.uuid IN $u "
                          "RETURN count(DISTINCT r) AS c", u=pure))
        visible = {
            "entities": _first_count(await _rows(
                graphiti, "MATCH (n:Entity) WHERE n.uuid IN $u AND NOT " + blocked_node("n")
                          + " RETURN count(n) AS c", u=entity_ids)),
            "edges": _first_count(await _rows(
                graphiti, "MATCH ()-[r:RELATES_TO]->() WHERE r.uuid IN $u RETURN count(r) AS c",
                u=edge_ids)),
            "derived_episodes": _first_count(await _rows(
                graphiti, "MATCH (n:Episodic) WHERE n.uuid IN $u AND NOT "
                          + blocked_node("n") + " RETURN count(n) AS c", u=derived_ids)),
        }
        if incident is None or any(v is None for v in visible.values()):
            visible_unknown = True
        for key, value in counts.items():
            area_totals[key] = area_totals.get(key, 0) + value
        if any(c in ("mixed", "exposed") for c in {**area.entities, **area.edges, **area.communities}.values()):
            write_pause.add(group)
        derived_groups.update(g for g in area.derived.values() if _inert_id(g) is not None)
        if any(_inert_id(g) is None for g in area.derived.values()):
            visible_unknown = True
        per_episode.append({"episode": uuid, "group": group, "area_counts": counts,
                            "edges_removed_with_pure_entities": incident,
                            "derived_objects_visible_today": visible,
                            "derived_groups": _groups(area.derived.values())})

    unknown_objects = await _rows(graphiti, "MATCH (e:Episodic) WHERE " + unknown_lineage("e")
                                  + " RETURN e.uuid AS uuid, e.group_id AS grp, "
                                  "CASE WHEN coalesce(e.source_description,'') STARTS WITH 'l3_profile:' THEN 'l3_profile' "
                                  "WHEN coalesce(e.episode_kind,'') = 'chat_summary' THEN 'chat_summary' ELSE 'chat_turn' END AS kind "
                                  "ORDER BY grp, uuid LIMIT $limit", limit=limit + 1) if details else []
    gap_objects = await _rows(graphiti, """
        MATCH (n:Entity) WHERE NOT EXISTS { MATCH (:Episodic)-[:MENTIONS]->(n) }
        RETURN n.uuid AS uuid, n.group_id AS grp, 'Entity' AS label LIMIT $limit
        UNION ALL
        MATCH ()-[r:RELATES_TO]->() WHERE size(coalesce(r.episodes,[])) = 0
        RETURN r.uuid AS uuid, r.group_id AS grp, 'RELATES_TO' AS label LIMIT $limit""", limit=limit + 1) if details else []
    unknown = await _rows(graphiti, "MATCH (e:Episodic) WHERE " + unknown_lineage("e") + """
        RETURN e.group_id AS grp,
               CASE WHEN coalesce(e.source_description,'') STARTS WITH 'l3_profile:' THEN 'l3_profile'
                    WHEN coalesce(e.episode_kind,'') = 'chat_summary' THEN 'chat_summary' ELSE 'chat_turn' END AS kind,
               count(e) AS n ORDER BY grp, kind""")
    gap_entities = await _rows(graphiti, "MATCH (n:Entity) WHERE NOT EXISTS { MATCH (:Episodic)-[:MENTIONS]->(n) } "
                                         "RETURN n.group_id AS grp, count(n) AS n ORDER BY grp")
    gap_edges = await _rows(graphiti, "MATCH ()-[r:RELATES_TO]->() WHERE size(coalesce(r.episodes,[])) = 0 "
                                      "RETURN r.group_id AS grp, count(r) AS n ORDER BY grp")
    gap_comms = await _rows(graphiti, "MATCH (c:Community) WHERE NOT EXISTS { MATCH (c)-[:HAS_MEMBER]->() } "
                                      "RETURN c.group_id AS grp, count(c) AS n ORDER BY grp")
    seedless = await _rows(graphiti, "MATCH (t:FractalErasure) WHERE t.status IS NULL "
                                     "RETURN t.target_uuid AS uuid, t.group_id AS grp ORDER BY uuid")
    unsettled = await _rows(graphiti, """
        MATCH (c:FractalIngestClaim) WHERE c.state IN ['PENDING','RECONCILIATION_REQUIRED']
          AND c.write_attempted_at IS NOT NULL AND c.late_settled_at IS NULL
        RETURN 'ingest' AS kind, c.group_id AS grp, c.state AS state, count(c) AS n
        UNION ALL
        MATCH (a:FractalChatWriteAttempt) WHERE a.state = 'OPEN'
        RETURN 'chat' AS kind, a.group_id AS grp, a.state AS state, count(a) AS n""")
    group_rows = await _rows(graphiti, "MATCH (e:Episodic) WHERE e.group_id IS NOT NULL "
                                       "RETURN DISTINCT e.group_id AS g")
    groups = {r["g"] for r in group_rows if isinstance(r, dict) and _inert_id(r.get("g"))}
    groups_malformed = sum(1 for r in group_rows
                           if not isinstance(r, dict) or _inert_id(r.get("g")) is None)
    seedless_clean = [{"uuid": _inert_text(t.get("uuid")), "group": _inert_text(t.get("grp"))}
                      for t in seedless[:MAX_REPORT_ROWS] if isinstance(t, dict)]
    # Only episodes whose area was actually computed prove their group
    # touched; skipped episodes prove neither touched nor untouched.
    touched = ({ep["group"] for ep in per_episode} | derived_groups | write_pause
               | {t["grp"] for t in seedless if isinstance(t, dict) and _inert_id(t.get("grp"))})
    visible_total = sum(v for e in per_episode
                        for v in e["derived_objects_visible_today"].values() if v is not None)
    return {
        "read_only": True,
        "legacy_flagged_objects": _count_rows(flagged_all, ("label", "grp")),
        "legacy_flagged_objects_truncated": len(flagged_all) > MAX_REPORT_ROWS,
        "flagged_episodes": len(flagged_eps),
        "flagged_episodes_truncated": flagged_truncated,
        "flagged_episode_duplicates_ignored": duplicates_ignored,
        "scope_complete": not skipped and not flagged_truncated and not visible_unknown
                          and groups_malformed == 0,
        "derived_visible_unknown": visible_unknown,
        "groups_malformed": groups_malformed,
        "flagged_episodes_skipped": skipped[:MAX_REPORT_ROWS],
        "reasons": {
            "LEGACY_FLAG_NOT_MIGRATED": {
                "objects_hidden_today": sum(_count(r.get("n")) for r in flagged_all
                                            if isinstance(r, dict)),
                "derived_objects_visible_today_that_migration_would_restrict": visible_total},
            "AREA_AFTER_MIGRATION": area_totals,
            "GROUP_WRITE_PAUSE": _groups(write_pause),
            "UNKNOWN_LINEAGE_DERIVED_KIND": {
                "total": sum(_count(r.get("n")) for r in unknown if isinstance(r, dict)),
                "by_group_and_kind": _count_rows(unknown, ("grp", "kind")),
                "rows_truncated": len(unknown) > MAX_REPORT_ROWS,
                "effect": "restricted as soon as any tombstone exists, until reviewed"},
            "LINEAGE_GAP": {
                "entities_without_mentions": _count_rows(gap_entities, ("grp",)),
                "edges_without_episodes": _count_rows(gap_edges, ("grp",)),
                "communities_without_members": _count_rows(gap_comms, ("grp",)),
                "rows_truncated": max(len(gap_entities), len(gap_edges), len(gap_comms)) > MAX_REPORT_ROWS,
                "total": sum(_count(r.get("n")) for r in gap_entities + gap_edges + gap_comms
                             if isinstance(r, dict)),
                "content": "unknown",
                "effect": "not restricted by variant B; lineage cannot reach them, so whether they contain erased "
                          "text is UNKNOWN (never read here; an erasure cannot find them)"},
            "UNSETTLED_WRITE_ATTEMPT": {
                "total": sum(_count(r.get("n")) for r in unsettled if isinstance(r, dict)),
                "by_group_and_state": _count_rows(unsettled, ("kind", "grp", "state")),
                "rows_truncated": len(unsettled) > MAX_REPORT_ROWS,
                "effect": "no effect until an erasure newer than the attempt exists in the group (any group for "
                          "chat); then model-assisted writes there pause until settled with evidence"},
            "TOMBSTONE_WITHOUT_SEED": {
                "total": len(seedless), "tombstones": seedless_clean,
                "tombstones_truncated": len(seedless) > MAX_REPORT_ROWS,
                "effect": "area unknown: derived objects of that group are held until decided"},
        },
        "effects_by_moment": {
            "on_deploy": "no restriction; flagged objects stay hidden themselves; nothing is deleted",
            "on_first_erasure_with_this_code": "derived-kind episodes without lineage are restricted until reviewed; "
                                               "only the erased object's own area and its group are paused",
            "on_migration_of_a_flag": "per flagged episode: AREA_AFTER_MIGRATION objects purged/held, GROUP_WRITE_PAUSE "
                                      "groups paused until rebuilt with an extractor",
        },
        "groups_seen": _groups(groups),
        "groups_touched_after_migration": _groups(touched),
        "groups_scope_unknown": _groups(scope_unknown),
        # An episode/group whose identity could not be read, or episodes
        # past the processing cap, could belong to any group: then no
        # group is proven untouched, however clean the rest looks.
        "groups_untouched_after_migration": [] if (
            flagged_truncated or groups_malformed or visible_unknown
            or any(s["reason"] == "IDENTITY_MALFORMED" for s in skipped))
            else _groups(groups - touched - scope_unknown),
        "per_episode": per_episode,
        "details": _details(flagged_eps, unknown_objects, gap_objects, seedless, limit) if details else None,
        "migration": "not performed; migrating = erase_node(uuid) for each flagged episode (soft), after owner approval",
    }


def _details(flagged_eps, unknown_objects, gap_objects, seedless, limit) -> dict:
    if type(limit) is not int or not 0 <= limit <= 10000:
        raise ValueError("invalid limit")
    def cap(rows, fields):
        objects = [{f: _inert_text(row.get(f)) for f in fields}
                   for row in rows[:limit] if isinstance(row, dict)]
        return {"objects": objects, "truncated": len(rows) > limit}
    return {
        "LEGACY_FLAG_NOT_MIGRATED": {
            "objects": [{"uuid": _inert_text(e.get("uuid")), "group": _inert_text(e.get("grp")),
                         "label": "Episodic"}
                        for e in flagged_eps[:limit] if isinstance(e, dict)],
            "truncated": len(flagged_eps) > limit},
        "UNKNOWN_LINEAGE_DERIVED_KIND": cap(
            [{"uuid": e.get("uuid"), "group": e.get("grp"), "kind": e.get("kind")}
             for e in unknown_objects[:limit] if isinstance(e, dict)],
            ("uuid", "group", "kind")) | {"truncated": len(unknown_objects) > limit},
        "LINEAGE_GAP": cap(
            [{"uuid": e.get("uuid"), "group": e.get("grp"), "label": e.get("label")}
             for e in gap_objects[:limit] if isinstance(e, dict)],
            ("uuid", "group", "label")) | {"truncated": len(gap_objects) > limit},
        "TOMBSTONE_WITHOUT_SEED": cap(
            [{"uuid": t.get("uuid"), "group": t.get("grp")}
             for t in seedless[:limit] if isinstance(t, dict)],
            ("uuid", "group")) | {"truncated": len(seedless) > limit},
        "note": "uuids only; no content is read into this report",
    }
