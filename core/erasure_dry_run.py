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
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON, MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier,
)

# The report is evidence for an owner decision, so every list it carries is
# bounded and every truncation is stated, never a silent subset. Flagged
# episodes each cost several queries, so their processing is capped too;
# past the cap the scope is honestly incomplete, not zero-and-clean.
MAX_FLAGGED_EPISODES = 10000
MAX_REPORT_ROWS = 1000
# A count cell past this is corrupt driver data, not evidence: accepting
# 10**30 would let one row inflate every total in the report.
MAX_COUNT = 10_000_000
_AREA_KEYS = {f"{label}_{cls}" for label in ("entity", "edge", "community")
              for cls in ("pure", "mixed", "exposed")} | {"derived_episode", "exposed_episode"}


def _count(value) -> int:
    """A corrupt count cell must not crash (or inflate) the whole report."""
    return value if type(value) is int and 0 <= value <= MAX_COUNT else 0


def _count_ok(value) -> bool:
    return type(value) is int and 0 <= value <= MAX_COUNT


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped every
    # row-classification site verbatim with its secret (2026-12-17
    # probe: 21/25 across _get/_snapshot_map/aggregates/_details).
    # Sync pure classification, no await point: a forged
    # BaseException is just "not that type", i.e. the malformed-row
    # handling each caller already has. Same mirror as
    # core/dedupe_review.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _get(row, key):
    """Read a driver row through the dict base class.

    A dict subclass with a lying ``get`` must not invent a clean group
    or a zero count for a row that really says otherwise.
    """
    if not _isinstance_safe(row, dict):
        return None
    try:
        return dict.get(row, key)
    except TypeError:
        # __class__ claimed dict but the object is not one (fake-dict
        # probe 2026-12-17): malformed row, not a crashed report.
        return None


class _MalformedKey:
    """Placeholder preserving the count of a non-exact-str area key."""

    __slots__ = ()


def _snapshot_map(value) -> dict:
    """Base-class snapshot of an area map; non-dict means no evidence.

    Rebuilding the dict rehashes its keys, so a hostile __hash__
    (raising BaseException with a secret) or a str subclass key must
    never be reinserted verbatim (2026-12-17 probe): non-exact-str
    keys become placeholders, preserving the row count so the
    caller's inert-id checks still mark the scope unknown.
    """
    if not _isinstance_safe(value, dict):
        return {}
    try:
        items = list(dict.items(value))
    except TypeError:
        # Fake-dict (__class__ claims dict, object is not one):
        # no evidence, never a crashed report.
        return {}
    out = {}
    for k, v in items:
        out[k if type(k) is str else _MalformedKey()] = v
    return out


_HOSTILE = object()


def _safe_attr(obj, name):
    """Read one attribute of a seed/area object without trusting it.

    A hostile property raising KeyboardInterrupt/SystemExit with a
    secret message must not escape the report verbatim (2026-12-17
    probe); the caller treats _HOSTILE as unknown evidence, never as
    zero-and-clean. Sync read, no await point, so a real cancellation
    is not swallowed here.
    """
    try:
        return getattr(obj, name, None)
    except BaseException:
        return _HOSTILE


# Blank-rendering glyphs (braille blank, object replacement, Hangul/Khmer
# fillers, CGJ) and private-use/noncharacter code points render as nothing
# or as a missing glyph: "personal" + U+2800 is a parallel partition that
# reads exactly like the real group in the report.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing inside an id/label, so category
# filters miss them: "personal" + U+180B is the same parallel
# partition as the blank glyphs above.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mc-category viramas/musical stems render as nothing after a Latin base
# yet are spacing marks, so category filters miss them: "personal" +
# U+A9C0 is the same parallel-partition twin as the blank glyphs above.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible_base(value: str) -> bool:
    # Punctuation/currency alone ("...", "$") is not an identity or label
    # a reader can inspect; letters, numbers and symbols like ☀/😀 are.
    # Blank glyphs and viramas are excluded despite their Lo/Mc category.
    return any(
        ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        and unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                         "Nd", "Nl", "No", "So")
        for ch in value)


def _inert_id(value) -> str | None:
    """An exact identifier, or None: never cleaned into a different identity.

    Padded/bidi/zero-width/whitespace-bearing uuids and group ids are
    look-alikes of real ones; counting them as their own group would let
    the report call the real group untouched. Unhashable cells (list/dict
    from a corrupt driver row) must not crash the report either.
    """
    if type(value) is not str or not 1 <= len(value) <= 512:
        return None
    if any(ch.isspace() or ch in "/\\[]"
           or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
               # Box/colon separator twins (central registries): render as
               # "velan|x"/"velan:x" yet keyed a parallel id beside it.
               or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               or ch in IDENTIFIER_COLON_LOOKALIKES
               # Dash/underscore/apostrophe twins ("velan\u2010x")
               # render as "velan-x" yet partition separately, so the
               # report could call the real group untouched
               # (2026-12-16 probe); honest ASCII -/_/. stay legal.
               or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           or ch in _BLANK_GLYPHS
           or ch in _MC_VIRAMAS or ch in _FORMAT_MN
           or "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
           or unicodedata.category(ch) in {"Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp"}
           for ch in value):
        return None
    # An invisible/combining-only id attests an object nobody can name;
    # a real identifier carries a visible letter/number/So base.
    if not _has_visible_base(value):
        return None
    # NFKC twins (Kelvin sign, fullwidth) and mixed-script homoglyphs
    # render as a real group/uuid while partitioning separately; the
    # report must not call the real group untouched because the flagged
    # episode hid under its look-alike.
    if unicodedata.normalize("NFKC", value) != value:
        return None
    if is_mixed_script_identifier(value):
        return None
    if has_identifier_dot_lookalike(value):
        return None
    return value


def _inert_text(value, cap: int = 128) -> str | None:
    """Bounded single-line label for report rows; None stays None."""
    if value is None:
        return None
    if type(value) is not str:
        return None
    cleaned = "".join(ch for ch in value[: cap * 4]
                      if ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
                      and ch not in _FORMAT_MN
                      and unicodedata.category(ch) not in {"Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp"})
    cleaned = cleaned[:cap]
    # A punctuation/currency-only label ("...", "$") attests a kind/state
    # nobody can read; "" is this report's honest unreadable marker.
    if cleaned and not _has_visible_base(cleaned):
        return ""
    return cleaned


def _groups(values) -> list:
    return sorted({v for v in values if _inert_id(v) is not None})


# Group-identity skeleton, collision detection only (ids stay verbatim):
# a pure-script respelling ("ace" beside Cyrillic "асе", Cherokee,
# Armenian, palochka) or a same-script twin ("personal" beside
# "persona1"/"personaI", "groupO" beside "group0") passes _inert_id
# alone -- the within-id mixed-script check cannot see across ids --
# yet partitions separately, so the report could call the real group
# untouched while the flagged episode hid under its visual twin
# (2026-12-16 probe). Tables mirror Observer/access_gate; the rare
# glyphs come from the central registry, never re-typed. Only the
# classic l/I/1 and O/0 fold; S/5, Z/2, B/8 and multi-glyph rn/m,
# cl/d, vv/w stay distinct (standing judgement).
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "ѕ": "s", "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
    "ι": "i", "κ": "k", "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H", "Ι": "I", "Κ": "K",
    "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _skeleton_key(value: str) -> str:
    return value.translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _twin_collisions(values) -> set:
    """Distinct inert ids sharing one visual skeleton."""
    by_key: dict[str, set] = {}
    for value in values:
        if _inert_id(value) is not None:
            by_key.setdefault(_skeleton_key(value), set()).add(value)
    return {v for vs in by_key.values() if len(vs) > 1 for v in vs}


def _count_rows(rows, fields) -> list:
    """Sanitised aggregate rows: inert labels, honest counts, bounded.

    Identity fields (grp/group/uuid) are never cleaned into a different
    identity: a bidi-bearing group becomes None, not the real group.
    """
    out = []
    for row in rows[:MAX_REPORT_ROWS]:
        if not _isinstance_safe(row, dict):
            continue
        clean = {f: (_inert_id(_get(row, f)) if f in ("grp", "group", "uuid")
                     else _inert_text(_get(row, f))) for f in fields}
        clean["n"] = _count(_get(row, "n"))
        out.append(clean)
    return out


def _aggregate_malformed(rows) -> int:
    """Rows whose count cannot be trusted: totals undercount by these."""
    return sum(1 for row in rows
               if not _isinstance_safe(row, dict) or not _count_ok(_get(row, "n")))


def _aggregate_total(rows) -> int:
    return sum(_count(_get(row, "n")) for row in rows if _isinstance_safe(row, dict))


def _first_count(rows, cap: int = MAX_COUNT) -> int | None:
    """Count from a one-row aggregate; no row means unknown, not zero.

    A count past ``cap`` (e.g. more visible entities than the area
    holds) is corrupt, not evidence, and reads as unknown.
    """
    if not rows or not _isinstance_safe(rows[0], dict) or not _count_ok(_get(rows[0], "c")) \
            or _get(rows[0], "c") > cap:
        return None
    return _get(rows[0], "c")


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
    area_groups_all: set = set()
    skipped, scope_unknown = [], set()
    # Duplicate uuid rows must not double-count one episode's area; the
    # same uuid under two groups is an identity conflict, so neither copy
    # speaks. Past the processing cap the scope is incomplete, stated.
    flagged_truncated = len(flagged_eps) > MAX_FLAGGED_EPISODES
    _uuid_groups: dict[str, set] = {}
    for _ep in flagged_eps[:MAX_FLAGGED_EPISODES]:
        if _isinstance_safe(_ep, dict) and _inert_id(_get(_ep, "uuid")) and _inert_id(_get(_ep, "grp")):
            _uuid_groups.setdefault(_get(_ep, "uuid"), set()).add(_get(_ep, "grp"))
    conflicted = {u for u, gs in _uuid_groups.items() if len(gs) > 1}
    seen: dict[str, str | None] = {}
    duplicates_ignored = 0
    visible_unknown = False
    for ep in flagged_eps[:MAX_FLAGGED_EPISODES]:
        if not _isinstance_safe(ep, dict):
            skipped.append({"uuid": None, "group": None, "reason": "IDENTITY_MALFORMED"})
            continue
        uuid, group = _inert_id(_get(ep, "uuid")), _inert_id(_get(ep, "grp"))
        if uuid is None or group is None:
            skipped.append({"uuid": _inert_id(_get(ep, "uuid")), "group": _inert_id(_get(ep, "grp")),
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
        seed_group = _safe_attr(seed, "group_id") if seed is not None else None
        if seed is None or seed_group is _HOSTILE or _inert_id(seed_group) != group:
            # Episode vanished/unflagged between the two reads, its seed
            # read failed, or it moved groups: its area is unknown, not
            # zero-and-clean. Report it as skipped (scope_complete=False)
            # and keep its groups out of both touched and untouched —
            # neither claim is proven for them. Other episodes still count.
            reason = "SEED_UNAVAILABLE" if seed is None or seed_group is _HOSTILE \
                else "SCOPE_CHANGED"
            skipped.append({"uuid": uuid, "group": group, "reason": reason})
            scope_unknown.add(group)
            if seed is not None and seed_group is not _HOSTILE \
                    and _inert_id(seed_group) is not None:
                scope_unknown.add(seed_group)
            continue
        try:
            area = await compute_area(graphiti, seed)
        except Exception:
            # One episode's area failure must not destroy the whole
            # report, nor be smoothed into a zero area.
            skipped.append({"uuid": uuid, "group": group, "reason": "AREA_UNAVAILABLE"})
            scope_unknown.add(group)
            continue
        # Snapshot area maps through the dict base class and count them
        # here: a lying counts()/get()/__len__ must not mint or hide
        # objects, and an unknown class is unknown, not silently zero.
        raw_maps = {name: _safe_attr(area, name) for name in
                    ("entities", "edges", "communities", "derived", "groups")}
        if any(v is _HOSTILE for v in raw_maps.values()):
            visible_unknown = True
        entities = _snapshot_map(raw_maps["entities"])
        edges = _snapshot_map(raw_maps["edges"])
        communities = _snapshot_map(raw_maps["communities"])
        derived = _snapshot_map(raw_maps["derived"])
        # Groups of objects found through derived episodes: ignoring
        # area.groups called such a group untouched/unpaused while a
        # mixed object of the area lives there (2026-12-16 probe).
        area_groups = _snapshot_map(raw_maps["groups"])
        if not _isinstance_safe(raw_maps["groups"], dict) \
                or any(_inert_id(u) is None or _inert_id(g) is None
                       for u, g in area_groups.items()):
            visible_unknown = True
        area_groups = {u: g for u, g in area_groups.items()
                       if _inert_id(u) is not None and _inert_id(g) is not None}
        area_groups_all.update(area_groups.values())
        exposed_eps = _safe_attr(area, "exposed_episodes")
        exposed_n = (len(list.__getitem__(exposed_eps, slice(None)))
                     if type(exposed_eps) is list else 0)
        if type(exposed_eps) is not list:
            visible_unknown = True
        counts = {}
        # Exact-string classes only: a hostile __eq__ forged "pure"
        # (or raised BaseException with a secret) through tuple
        # membership, and {**entities} rehashed hostile keys
        # (2026-12-17 probe). Classified pairs carry inert ids only.
        classified = []
        for label, items in (("entity", entities), ("edge", edges),
                             ("community", communities)):
            for u, cls in items.items():
                if type(cls) is not str or cls not in ("pure", "mixed", "exposed"):
                    visible_unknown = True
                    continue
                counts[f"{label}_{cls}"] = counts.get(f"{label}_{cls}", 0) + 1
                if _inert_id(u) is not None:
                    classified.append((label, u, cls))
        counts["derived_episode"] = len(derived)
        counts["exposed_episode"] = exposed_n
        entity_ids = sorted(u for u in entities if _inert_id(u) is not None)
        edge_ids = sorted(u for u in edges if _inert_id(u) is not None)
        derived_ids = sorted(u for u in derived if _inert_id(u) is not None)
        if len(entity_ids) != len(entities) or len(edge_ids) != len(edges) \
                or len(derived_ids) != len(derived) \
                or any(_inert_id(u) is None for u in communities) \
                or (type(exposed_eps) is list and any(
                    _inert_id(u) is None
                    for u in list.__getitem__(exposed_eps, slice(None)))):
            visible_unknown = True
        incident = 0
        pure = sorted({u for label, u, c in classified
                       if label == "entity" and c == "pure"})
        if pure:
            incident = _first_count(await _rows(
                graphiti, "MATCH (n:Entity)-[r:RELATES_TO]-() WHERE n.uuid IN $u "
                          "RETURN count(DISTINCT r) AS c", u=pure))
        # Visible cannot exceed the ids asked about; more is corrupt.
        visible = {
            "entities": _first_count(await _rows(
                graphiti, "MATCH (n:Entity) WHERE n.uuid IN $u AND NOT " + blocked_node("n")
                          + " RETURN count(n) AS c", u=entity_ids), cap=len(entity_ids)),
            "edges": _first_count(await _rows(
                graphiti, "MATCH ()-[r:RELATES_TO]->() WHERE r.uuid IN $u RETURN count(r) AS c",
                u=edge_ids), cap=len(edge_ids)),
            "derived_episodes": _first_count(await _rows(
                graphiti, "MATCH (n:Episodic) WHERE n.uuid IN $u AND NOT "
                          + blocked_node("n") + " RETURN count(n) AS c", u=derived_ids),
                cap=len(derived_ids)),
        }
        if incident is None or any(v is None for v in visible.values()):
            visible_unknown = True
        for key, value in counts.items():
            area_totals[key] = area_totals.get(key, 0) + value
        if any(c in ("mixed", "exposed") for _, _, c in classified):
            write_pause.add(group)
        # The pause follows the held objects into their own groups,
        # not only the flagged episode's group.
        write_pause.update(
            area_groups[u]
            for _, u, c in classified
            if c in ("mixed", "exposed") and u in area_groups)
        derived_groups.update(g for g in derived.values() if _inert_id(g) is not None)
        if any(_inert_id(g) is None for g in derived.values()):
            visible_unknown = True
        per_episode.append({"episode": uuid, "group": group, "area_counts": counts,
                            "edges_removed_with_pure_entities": incident,
                            "derived_objects_visible_today": visible,
                            "derived_groups": _groups(derived.values()),
                            "area_groups": _groups(area_groups.values())})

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
    groups = {_get(r, "g") for r in group_rows if _isinstance_safe(r, dict) and _inert_id(_get(r, "g"))}
    groups_malformed = sum(1 for r in group_rows
                           if not _isinstance_safe(r, dict) or _inert_id(_get(r, "g")) is None)
    seedless_clean = [{"uuid": _inert_id(_get(t, "uuid")), "group": _inert_id(_get(t, "grp"))}
                      for t in seedless[:MAX_REPORT_ROWS] if _isinstance_safe(t, dict)]
    # A malformed aggregate/seedless row undercounts its total and could
    # belong to any group: scope is then incomplete and no group is
    # proven untouched, however clean the readable rows look.
    aggregate_malformed = sum(_aggregate_malformed(rows) for rows in
                              (flagged_all, unknown, gap_entities, gap_edges,
                               gap_comms, unsettled))
    seedless_malformed = sum(1 for t in seedless
                             if not _isinstance_safe(t, dict)
                             or _inert_id(_get(t, "uuid")) is None
                             or _inert_id(_get(t, "grp")) is None)
    rows_malformed = aggregate_malformed + seedless_malformed
    # Only episodes whose area was actually computed prove their group
    # touched; skipped episodes prove neither touched nor untouched.
    touched = ({ep["group"] for ep in per_episode} | derived_groups | write_pause
               | area_groups_all
               | {_get(t, "grp") for t in seedless if _isinstance_safe(t, dict) and _inert_id(_get(t, "grp"))})
    visible_total = sum(v for e in per_episode
                        for v in e["derived_objects_visible_today"].values() if v is not None)
    # Two visually identical group ids anywhere in the evidence make
    # every touched/untouched claim about either unreadable: the
    # reader cannot tell which partition a row names. Data stays
    # verbatim, but scope is incomplete, the twins are scope-unknown
    # and no group is proven untouched (fail-closed, as in Observer).
    twin_groups = _twin_collisions(
        list(groups) + list(touched) + list(scope_unknown)
        + [ep["group"] for ep in per_episode]
        + [g for ep in per_episode
           for g in ep["derived_groups"] + ep["area_groups"]]
        + [_get(r, "grp") for rows in (flagged_all, unknown, gap_entities,
                                       gap_edges, gap_comms, unsettled,
                                       flagged_eps, seedless)
           for r in rows if _isinstance_safe(r, dict)])
    scope_unknown |= twin_groups
    return {
        "read_only": True,
        "legacy_flagged_objects": _count_rows(flagged_all, ("label", "grp")),
        "legacy_flagged_objects_truncated": len(flagged_all) > MAX_REPORT_ROWS,
        "flagged_episodes": len(flagged_eps),
        "flagged_episodes_truncated": flagged_truncated,
        "flagged_episode_duplicates_ignored": duplicates_ignored,
        "scope_complete": not skipped and not flagged_truncated and not visible_unknown
                          and groups_malformed == 0 and rows_malformed == 0
                          and not twin_groups,
        "groups_twin_collision": _groups(twin_groups),
        "rows_malformed": rows_malformed,
        "derived_visible_unknown": visible_unknown,
        "groups_malformed": groups_malformed,
        "flagged_episodes_skipped": skipped[:MAX_REPORT_ROWS],
        "reasons": {
            "LEGACY_FLAG_NOT_MIGRATED": {
                "objects_hidden_today": _aggregate_total(flagged_all),
                "derived_objects_visible_today_that_migration_would_restrict": visible_total},
            "AREA_AFTER_MIGRATION": area_totals,
            "GROUP_WRITE_PAUSE": _groups(write_pause),
            "UNKNOWN_LINEAGE_DERIVED_KIND": {
                "total": _aggregate_total(unknown),
                "by_group_and_kind": _count_rows(unknown, ("grp", "kind")),
                "rows_truncated": len(unknown) > MAX_REPORT_ROWS,
                "effect": "restricted as soon as any tombstone exists, until reviewed"},
            "LINEAGE_GAP": {
                "entities_without_mentions": _count_rows(gap_entities, ("grp",)),
                "edges_without_episodes": _count_rows(gap_edges, ("grp",)),
                "communities_without_members": _count_rows(gap_comms, ("grp",)),
                "rows_truncated": max(len(gap_entities), len(gap_edges), len(gap_comms)) > MAX_REPORT_ROWS,
                "total": _aggregate_total(gap_entities + gap_edges + gap_comms),
                "content": "unknown",
                "effect": "not restricted by variant B; lineage cannot reach them, so whether they contain erased "
                          "text is UNKNOWN (never read here; an erasure cannot find them)"},
            "UNSETTLED_WRITE_ATTEMPT": {
                "total": _aggregate_total(unsettled),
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
            flagged_truncated or groups_malformed or visible_unknown or rows_malformed
            or twin_groups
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
        # Identity fields whole or None: truncating a uuid to 128 chars
        # collides distinct objects into one migration target.
        objects = [{f: (_inert_id(_get(row, f)) if f in ("uuid", "group")
                        else _inert_text(_get(row, f))) for f in fields}
                   for row in rows[:limit] if _isinstance_safe(row, dict)]
        return {"objects": objects, "truncated": len(rows) > limit}
    return {
        "LEGACY_FLAG_NOT_MIGRATED": {
            "objects": [{"uuid": _inert_id(_get(e, "uuid")),
                         "group": _inert_id(_get(e, "grp")),
                         "label": "Episodic"}
                        for e in flagged_eps[:limit] if _isinstance_safe(e, dict)],
            "truncated": len(flagged_eps) > limit},
        "UNKNOWN_LINEAGE_DERIVED_KIND": cap(
            [{"uuid": _get(e, "uuid"), "group": _get(e, "grp"), "kind": _get(e, "kind")}
             for e in unknown_objects[:limit] if _isinstance_safe(e, dict)],
            ("uuid", "group", "kind")) | {"truncated": len(unknown_objects) > limit},
        "LINEAGE_GAP": cap(
            [{"uuid": _get(e, "uuid"), "group": _get(e, "grp"), "label": _get(e, "label")}
             for e in gap_objects[:limit] if _isinstance_safe(e, dict)],
            ("uuid", "group", "label")) | {"truncated": len(gap_objects) > limit},
        "TOMBSTONE_WITHOUT_SEED": cap(
            [{"uuid": _get(t, "uuid"), "group": _get(t, "grp")}
             for t in seedless[:limit] if _isinstance_safe(t, dict)],
            ("uuid", "group")) | {"truncated": len(seedless) > limit},
        "note": "uuids only; no content is read into this report",
    }
