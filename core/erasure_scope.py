"""Affected area of an erasure, its containment, rebuild and evidence (variant B).

Lineage used (all explicit in the graph, no model involved):
  * Graphiti: Episodic-[:MENTIONS]->Entity, RELATES_TO.episodes, Episodic.entity_edges,
    Community-[:HAS_MEMBER]->Entity, and the previous-episode window (10 episodes) plus every
    later episode that mentions an already affected entity ("exposed": its extraction saw
    affected text, so its derived objects are suspect);
  * Fractal: derived_source_ids, recall_source_ids, summarized_turns on chat turns, chat
    summaries and L3 profiles, followed transitively to any depth and across groups.
Classes: pure (only the erased text produced it; purged), mixed (blended with other sources;
rebuilt), exposed (suspect; cleared by a content screen or rebuilt), derived (agent-derived
episodes in the chain; kept hidden until the owner decides).

Phase 2 (scope_erasure) is idempotent; rebuild_area commits only at an unchanged erasure
revision and records per-object evidence. Nothing here deletes a tombstone.

Evidence that reopens an object is *re-derivation from clean live sources*: an edge fact is
extracted again from its live source episode with no previous episodes, an entity summary is
rebuilt from such edges, and an object no live source supports is deleted. A token screen of the
stored text is only a post-check on the re-derived text, never the basis: a paraphrase of erased
content carries none of its tokens.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import islice
from uuid import uuid4

from core.datetime_utils import normalize_dt
from core.driver_bounds import bounded_await
from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier,
    redact_credential_text)
from core.erasure_guard import (
    LOCK_ERASURE_CONTROL, OPEN_STATUSES, UNSETTLED_CHAT, UNSETTLED_INGEST, ErasureFenceChanged, blocked_node,
    read_erasure_state, token_hashes, active_recall_claim, ingest_crosses_erasure, ingest_erasure_relation,
)

WINDOW = 10
# One query may legitimately return a whole group's affected area, so the cap
# is generous; past it the scope is refused loudly (the tombstone stays
# PENDING_SCOPE) instead of materialising an unbounded driver result or,
# worse, publishing a silently truncated area as if it were complete.
MAX_ROWS = 200_000
MAX_ID_CHARS = 512
_CLASSES = {"pure", "mixed", "exposed", "derived"}


def _event_markers(event_id: str) -> list[str]:
    """Every marker this event can own, exact: "<event_id>:<cls>".

    Matching/stripping by the "event_id:" PREFIX is ambiguous because
    ":" is a legal id character (guard/scope both accept "ev:derived"):
    event "ev" prefix-matched "ev:derived:exposed", so marking,
    committing or closing "ev" stripped another open erasure's
    quarantine and rebuild("ev") could purge its objects
    (2026-12-16 probe). The class set is closed, so the exact marker
    list is finite; a marker outside it is not this event's to strip
    (readers still block on any non-empty quarantine list).
    """
    return [f"{event_id}:{cls}" for cls in sorted(_CLASSES)]
# Blank-rendering glyphs and private-use/noncharacter code points render as
# nothing or a missing glyph (same policy as erasure_dry_run._inert_id):
# "personal" + U+2800 is a parallel partition reading exactly like the real
# group, so an erasure scoped to it would publish the real area untouched.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing inside an id, so category
# filters miss them and mixed-script detection only caught them
# incidentally: "personal" + U+180B is the same parallel
# partition as the blank glyphs above (same set as
# erasure_dry_run). Refused explicitly here.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Mc viramas/musical stems render as nothing after a Latin base yet are
# spacing marks, so category filters miss them (same set as
# erasure_dry_run): "personal" + U+A9C0 is a parallel partition an
# erasure could scope to while the real group stays untouched. Refused
# explicitly here, not only incidentally via mixed-script detection.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible_base(value: str) -> bool:
    # Punctuation/currency alone ("...", "$") is not an identity a reader
    # can inspect; letters, numbers and symbols like ☀/🧠 are. Blank
    # glyphs and viramas are excluded despite their Lo/Mc category.
    return any(
        ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
        and ch not in _FORMAT_MN
        and unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                         "Nd", "Nl", "No", "So")
        for ch in value)
_LIVE = "coalesce({a}.deleted,false) = false AND NOT EXISTS {{ MATCH (:FractalErasure {{target_uuid:{a}.uuid}}) }}"


def _live(alias: str) -> str:
    return _LIVE.format(a=alias)


def _inert_id(value) -> str | None:
    """An exact identifier, or None: never cleaned into a different identity.

    Padded/bidi/zero-width/whitespace-bearing ids are look-alikes of real
    ones; treating one as its own identity would let an erasure publish a
    scope that never touched the real object.
    """
    if type(value) is not str or not 1 <= len(value) <= MAX_ID_CHARS:
        return None
    if any(ch.isspace() or ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN
           or ch in "/\\[]" or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
               # Box/colon separator twins (central registries): render as
               # "velan|x"/"velan:x" yet keyed a parallel id beside it.
               or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
               or ch in IDENTIFIER_COLON_LOOKALIKES
               # Dash/underscore/apostrophe twins ("velan\u2010x")
               # render as "velan-x" yet scope a parallel identity
               # (2026-12-16 probe); honest ASCII -/_/. stay legal.
               or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           or unicodedata.category(ch) in {"Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp", "Me"}
           for ch in value):
        return None
    if has_identifier_dot_lookalike(value):
        return None
    # An invisible/combining/punctuation/currency-only id attests an
    # object nobody can name; a real identifier carries a visible base.
    if not _has_visible_base(value):
        return None
    if any("\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef" for ch in value):
        return None
    # NFD/fullwidth twins and mixed-script homoglyphs are a second identity
    # for the same visible id (same policy as erasure_guard._clean_id): an
    # erasure scoped to the twin never touches the real object, yet would
    # publish its area as complete.
    if unicodedata.normalize("NFKC", value) != value or is_mixed_script_identifier(value):
        return None
    return value


def _require_id(value, what: str) -> str:
    if _inert_id(value) is None:
        raise ValueError(f"invalid {what}: {value!r:.80}")
    return value


def _id_list(value, what: str) -> list[str]:
    """A stored/passed id list, exact: a bare string is not a list of ids
    (list("abc") would seed an erasure with entities 'a', 'b', 'c'), and a
    dirty entry fails closed instead of being dropped from the scope."""
    if type(value) not in (list, tuple) or len(value) > MAX_ROWS:
        raise ValueError(f"invalid {what}")
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        _require_id(item, what)
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _count(value, what: str) -> int:
    """An aggregate count cell, exact: True is not 1, "1" is not 1, and a
    missing/negative count is unknown state, never zero-and-clean."""
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {what} count: {value!r:.80}")
    return value


def _valid_at(value) -> str:
    """Seed valid_at, exact: it is compared lexicographically in Cypher to
    bound the exposed window, so a garbage/oversized value ("9999...") would
    silently empty that window and publish an incomplete area as complete.
    Empty means unknown (window from the start); anything else must parse."""
    if type(value) is not str or len(value) > 64:
        raise ValueError("invalid seed valid_at")
    if not value:
        return value
    if value != value.strip():
        raise ValueError("invalid seed valid_at")
    # The raw spelling must never reach the lexicographic Cypher
    # comparison: basic ("20261216") and week ("2026-W51-3") spellings
    # sort after every extended "2026-12-..." timestamp, so the exposed
    # window silently emptied and an incomplete area published as
    # complete; a space separator, Z suffix or non-UTC offset likewise
    # sorts away from the moment it states, and fromisoformat silently
    # truncated 7+-digit fractions. Canonicalise through the hardened
    # normalize_dt (UTC ISO, the spelling stored timestamps sort by);
    # anything it refuses is refused here, never an empty window.
    moment = normalize_dt(value)
    if moment is None:
        raise ValueError("invalid seed valid_at")
    return moment.isoformat()


class ErasureScopeTooLarge(ValueError):
    """A scope query returned more rows than may be materialised; the
    erasure stays pending rather than publishing a partial area."""


async def _checkpoint(name: str) -> None:  # test hook: lets a test interleave an event
    return None


_DRIVER_TIMEOUT = 180.0
_EXTRACTOR_TIMEOUT = 180.0


def _driver_error(exc: Exception) -> RuntimeError:
    # Raw driver text carried the bolt URI with its password into
    # callers/logs (2026-12-16 probe); keep a bounded, redacted,
    # single-line detail so the failure stays diagnosable.
    try:
        text = str(exc)[:512]
        # Central redactor: the local two-regex copy leaked quoted/
        # multi-word passphrases, prefixed keys, auth headers and
        # homoglyph/fullwidth spellings (probed 2026-12-17).
        text = redact_credential_text(text)
        text = "".join(ch if ch.isprintable() else "?" for ch in text)[:160]
    except BaseException:  # noqa: BLE001 - hostile __str__ raised
        # KeyboardInterrupt/custom BaseException with the bolt secret
        # verbatim (2026-12-17 probe); detail is optional, leak is not.
        return RuntimeError("erasure driver query failed")
    return RuntimeError(f"erasure driver query failed: {text}")


async def _execute(graphiti, cypher: str, **params):
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested FORGED after the budget and
    # LATE after 1s as scope rows, and a driver-raised TimeoutError
    # masqueraded as budget expiry. Abandoned call discarded, never
    # attested; timeout = scope unknown, erasure stays pending.
    # Sync surface separately (2026-12-17 probe, erasure_guard twin):
    # evaluating the driver call inside the await's try let a hostile
    # driver/execute_query property or sync raise escape verbatim --
    # KeyboardInterrupt/SystemExit/custom BaseException with the bolt
    # secret, sync CancelledError as outer cancellation, sync
    # TimeoutError as budget expiry. bounded_await only converts what
    # the awaitable itself raises.
    try:
        probe = graphiti.driver.execute_query(cypher, **params)
    except BaseException:  # noqa: BLE001 - sync surface, no await point
        raise RuntimeError("erasure driver query failed") from None
    try:
        return await bounded_await(probe, _DRIVER_TIMEOUT)
    except asyncio.CancelledError:
        raise
    except TimeoutError:
        raise RuntimeError("erasure driver query timed out") from None
    except Exception as exc:
        raise _driver_error(exc) from None


def _class_claim_is_real(value) -> bool:
    # Generic-stream arm guard (mirror of core/provenance): an object
    # whose __class__ claim disagrees with its real type must not fall
    # through to its inventing __iter__ and attest scope rows it never
    # stored (2026-12-17 probe: claim=int/object/float/bool/str/dict/
    # set/bytes invented ep:forged-* rows; claim=list/tuple already
    # failed closed via the base-class reads). Honest generators and
    # driver record streams claim their real type.
    try:
        return value.__class__ is type(value)
    except BaseException:  # noqa: BLE001 - raising claim attests nothing
        return False


async def _rows(graphiti, cypher: str, **params) -> list[dict]:
    result = await _execute(graphiti, cypher, **params)
    # Whole records surface is sync (2026-12-17 probe): hostile
    # records property, records __iter__/generator, or row mapping
    # keys() raised BaseException with the secret verbatim, past
    # every caller's except Exception. Unreadable records attest
    # no scope, so refuse cleanly like the None arm.
    try:
        records = getattr(result, "records", None)
        # Real-type subclass check, not isinstance/type-is: a list/
        # tuple subclass fell through to islice(records) and its
        # __iter__ invented scope rows over empty storage (2026-12-16
        # probe); base-class getitem reads only what is stored.
        # isinstance() also consults a spoofed __class__ claim, so
        # classify by type(records) (2026-12-17 probe).
        if issubclass(type(records), list):
            records = list.__getitem__(records, slice(0, MAX_ROWS + 1))
        elif issubclass(type(records), tuple):
            records = tuple.__getitem__(records, slice(0, MAX_ROWS + 1))
        elif records is None or not _class_claim_is_real(records):
            raise ValueError("driver result without records")
        else:
            records = islice(records, MAX_ROWS + 1)
        rows = [dict(r) for r in records]
    except BaseException:  # noqa: BLE001 - sync surface, no await point;
        # also converts our own None-arm ValueError to the same clean
        # message, so a hostile ValueError(secret) cannot ride through.
        raise ValueError("driver result without records") from None
    if len(rows) > MAX_ROWS:
        raise ErasureScopeTooLarge(f"scope query exceeded {MAX_ROWS} rows; refusing a partial area")
    return rows


@dataclass
class Seed:
    target_uuid: str
    group_id: str
    valid_at: str
    entities: list[str] = field(default_factory=list)
    edges: list[str] = field(default_factory=list)


@dataclass
class Area:
    entities: dict[str, str] = field(default_factory=dict)     # uuid -> pure|mixed|exposed
    edges: dict[str, str] = field(default_factory=dict)
    communities: dict[str, str] = field(default_factory=dict)
    derived: dict[str, str] = field(default_factory=dict)      # episode uuid -> group_id
    exposed_episodes: list[str] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)       # uuid -> group of objects found through derived episodes

    def counts(self) -> dict:
        out: dict[str, int] = {}
        for label, items in (("entity", self.entities), ("edge", self.edges), ("community", self.communities)):
            for cls in items.values():
                out[f"{label}_{cls}"] = out.get(f"{label}_{cls}", 0) + 1
        out["derived_episode"] = len(self.derived)
        out["exposed_episode"] = len(self.exposed_episodes)
        return out


async def seed_from_node(graphiti, episode_uuid: str, *, flagged_only: bool = False) -> Seed | None:
    """Seed for an episode that still exists (dry run, or legacy-flagged episodes).

    flagged_only re-checks the legacy flag in the same read, so an episode
    unflagged (or erased) between listing and seeding yields no seed
    instead of an area computed for a scope that no longer applies.
    """
    # flagged_only="false" is truthy: it would seed only flagged episodes
    # while the caller believes it seeded any episode (or the reverse).
    if type(flagged_only) is not bool:
        raise TypeError("flagged_only must be a bool")
    _require_id(episode_uuid, "episode_uuid")
    rows = await _rows(graphiti, """
        MATCH (n:Episodic {uuid:$u})
        WHERE NOT $flagged_only OR n.deleted = true
        OPTIONAL MATCH (n)-[:MENTIONS]->(m:Entity)
        WITH n, collect(DISTINCT m.uuid) AS ents
        OPTIONAL MATCH ()-[r:RELATES_TO]->()
          WHERE r.group_id = n.group_id AND (n.uuid IN coalesce(r.episodes,[]) OR r.uuid IN coalesce(n.entity_edges,[]))
        RETURN n.group_id AS g, toString(n.valid_at) AS va, ents, collect(DISTINCT r.uuid) AS edges
        """, u=episode_uuid, flagged_only=flagged_only)
    if not rows:
        return None
    if len(rows) > 1:
        # Two episodes share one uuid: neither copy may speak for the seed.
        raise ValueError(f"duplicate episode identity: {episode_uuid!r:.80}")
    r = rows[0]
    va = r.get("va")
    return Seed(episode_uuid, _require_id(r.get("g"), "seed group_id"),
                _valid_at("" if va is None else va),
                _id_list(r.get("ents"), "seed entities"), _id_list(r.get("edges"), "seed edges"))


async def compute_area(graphiti, seed: Seed) -> Area:
    # A Seed built by hand (or from a dirty tombstone) must not smuggle a
    # look-alike identity or a bare-string id list into the scope.
    t = _require_id(seed.target_uuid, "seed target_uuid")
    g = _require_id(seed.group_id, "seed group_id")
    seed = Seed(t, g, _valid_at(seed.valid_at), _id_list(seed.entities, "seed entities"),
                _id_list(seed.edges, "seed edges"))
    area = Area()
    if seed.entities:
        for r in await _rows(graphiti, f"""
            UNWIND $ids AS id MATCH (e:Entity {{uuid:id}})
            OPTIONAL MATCH (o:Episodic)-[:MENTIONS]->(e) WHERE o.uuid <> $t AND {_live('o')}
            RETURN e.uuid AS uuid, count(o) AS others""", ids=seed.entities, t=t):
            area.entities[_require_id(r.get("uuid"), "entity uuid")] = \
                "mixed" if _count(r.get("others"), "entity others") else "pure"
    if seed.edges:
        for r in await _rows(graphiti, """
            UNWIND $ids AS id MATCH ()-[r:RELATES_TO {uuid:id}]->()
            RETURN r.uuid AS uuid, size([x IN coalesce(r.episodes,[]) WHERE x <> $t]) AS others""",
                             ids=seed.edges, t=t):
            area.edges[_require_id(r.get("uuid"), "edge uuid")] = \
                "mixed" if _count(r.get("others"), "edge others") else "pure"

    # Exposure: the previous-episode window, plus every later episode mentioning an affected entity.
    later = await _rows(graphiti, f"""
        MATCH (e:Episodic {{group_id:$g}}) WHERE e.uuid <> $t AND {_live('e')} AND toString(e.valid_at) >= $va
        WITH e ORDER BY e.valid_at ASC, e.uuid ASC LIMIT $w RETURN e.uuid AS uuid""", g=g, t=t, va=seed.valid_at, w=WINDOW)
    exposed = {_require_id(r.get("uuid"), "exposed episode uuid") for r in later}
    area.exposed_episodes = sorted(exposed)
    while True:
        rows = await _rows(graphiti, f"""
            MATCH (e:Episodic {{group_id:$g}})
            WHERE e.uuid <> $t AND {_live('e')} AND toString(e.valid_at) >= $va
              AND (e.uuid IN $exposed OR EXISTS {{ MATCH (e)-[:MENTIONS]->(n:Entity) WHERE n.uuid IN $affected }})
            RETURN e.uuid AS uuid, [(e)-[:MENTIONS]->(n:Entity) | n.uuid] AS mentioned""",
                           g=g, t=t, va=seed.valid_at, exposed=sorted(exposed), affected=sorted(area.entities))
        grew = False
        for r in rows:
            uuid = _require_id(r.get("uuid"), "exposed episode uuid")
            if uuid not in exposed:
                exposed.add(uuid)
                grew = True
            for u in _id_list(r.get("mentioned"), "mentioned entities"):
                if u not in area.entities:
                    area.entities[u] = "exposed"
                    grew = True
        if not grew:
            break
    area.exposed_episodes = sorted(exposed)
    if exposed:
        for r in await _rows(graphiti, """
            MATCH ()-[r:RELATES_TO {group_id:$g}]->()
            WHERE any(x IN coalesce(r.episodes,[]) WHERE x IN $exposed) RETURN DISTINCT r.uuid AS uuid""",
                             g=g, exposed=sorted(exposed)):
            area.edges.setdefault(_require_id(r.get("uuid"), "edge uuid"), "exposed")

    if area.entities:
        for r in await _rows(graphiti, """
            MATCH (c:Community {group_id:$g})-[:HAS_MEMBER]->(e:Entity) WHERE e.uuid IN $ids
            RETURN c.uuid AS uuid, collect(e.uuid) AS members""", g=g, ids=sorted(area.entities)):
            members = _id_list(r.get("members"), "community members")
            hard = any(area.entities.get(m) in ("pure", "mixed") for m in members)
            area.communities[_require_id(r.get("uuid"), "community uuid")] = "mixed" if hard else "exposed"

    # A receipt may refer to a derived object's UUID even when the object
    # has already been purged. The seed retains that identity. Exposed
    # graph objects also carry suspect text and can be receipt sources.
    await extend_lineage(graphiti, area, seed,
                         {t} | set(seed.entities) | set(seed.edges)
                         | set(area.entities) | set(area.edges) | set(area.communities))
    # A receipt may name an Entity extracted from a dependent episode rather
    # than the episode itself. Alternate the two traversals until no additional
    # episode is discovered; every iteration uses the full dependent set.
    while True:
        await close_derived_graph(graphiti, area, seed)
        previous = len(area.derived)
        await extend_lineage(graphiti, area, seed, set(area.groups))
        if len(area.derived) == previous:
            break
    return area


async def close_derived_graph(graphiti, area: Area, seed: Seed) -> None:
    """From every dependent episode found by lineage (any group) to what Graphiti extracted from it.

    A retelling in another group has its own entities, edges and summaries; hiding the episode alone would leave
    ``Entity.summary`` and ``edge.fact`` readable. Each such object is classified against INDEPENDENT sources only: a
    live episode that is neither the erased one nor itself dependent. None -> pure (purged with the area); at least
    one -> mixed (held until a clean rebuild from that source - never destroyed together with the dependent one).
    Identical text or a fresh UUID is not independence: a second retelling that carries lineage is dependent too, and
    one without lineage cannot be told from an independent source (documented limit for legacy writes)."""
    _require_id(seed.target_uuid, "seed target_uuid")
    if any(type(d) is not dict for d in (area.derived, area.entities, area.edges,
                                         area.communities, area.groups)):
        raise ValueError("invalid derived area")
    if not area.derived:
        return
    dep = sorted(set(dict.keys(area.derived)) | {seed.target_uuid})
    ents = await _rows(graphiti, f"""
        MATCH (d:Episodic)-[:MENTIONS]->(e:Entity) WHERE d.uuid IN $d AND d.uuid <> $t
        WITH DISTINCT e
        OPTIONAL MATCH (o:Episodic)-[:MENTIONS]->(e) WHERE NOT o.uuid IN $dep AND {_live('o')}
        RETURN e.uuid AS uuid, e.group_id AS g, count(o) AS others""", d=sorted(area.derived), t=seed.target_uuid, dep=dep)
    for r in ents:
        cls = "mixed" if _count(r.get("others"), "entity others") else "pure"
        # Reclassify on every round: an apparent independent source may
        # itself have become dependent through a newly discovered entity.
        uuid = _require_id(r.get("uuid"), "entity uuid")
        area.entities[uuid] = cls
        area.groups[uuid] = _require_id(r.get("g"), "entity group_id")
    edges = await _rows(graphiti, f"""
        MATCH ()-[r:RELATES_TO]->() WHERE any(x IN coalesce(r.episodes,[]) WHERE x IN $d)
        OPTIONAL MATCH (o:Episodic) WHERE o.uuid IN coalesce(r.episodes,[]) AND NOT o.uuid IN $dep AND {_live('o')}
        RETURN r.uuid AS uuid, r.group_id AS g, count(o) AS others""", d=sorted(area.derived), dep=dep)
    for r in edges:
        cls = "mixed" if _count(r.get("others"), "edge others") else "pure"
        uuid = _require_id(r.get("uuid"), "edge uuid")
        area.edges[uuid] = cls
        area.groups[uuid] = _require_id(r.get("g"), "edge group_id")
    touched = sorted({_require_id(r.get("uuid"), "entity uuid") for r in ents})
    if touched:
        for r in await _rows(graphiti, """
            MATCH (c:Community)-[:HAS_MEMBER]->(e:Entity) WHERE e.uuid IN $ids
            RETURN c.uuid AS uuid, c.group_id AS g, collect(e.uuid) AS members""", ids=touched):
            hard = any(area.entities.get(m) in ("pure", "mixed")
                       for m in _id_list(r.get("members"), "community members"))
            uuid = _require_id(r.get("uuid"), "community uuid")
            if area.communities.get(uuid) in (None, "exposed"):
                area.communities[uuid] = "mixed" if hard else "exposed"
            area.groups[uuid] = _require_id(r.get("g"), "community group_id")


async def extend_lineage(graphiti, area: Area, seed: Seed, frontier: set[str]) -> None:
    """Follow explicit derived/recall/summary lineage lists to any depth, in any group."""
    _require_id(seed.target_uuid, "seed target_uuid")
    if type(area.derived) is not dict or type(frontier) not in (set, frozenset, list, tuple):
        raise ValueError("invalid lineage frontier")
    known = set(dict.keys(area.derived)) | {seed.target_uuid}
    frontier = {_require_id(u, "lineage frontier id") for u in frontier}
    while frontier:
        rows = await _rows(graphiti, """
            MATCH (x:Episodic)
            WHERE x.uuid <> $t AND NOT x.uuid IN $known
              AND any(fz_lid IN coalesce(x.derived_source_ids,[]) + coalesce(x.recall_source_ids,[])
                         + coalesce(x.summarized_turns,[]) WHERE fz_lid IN $frontier)
            RETURN x.uuid AS uuid, x.group_id AS g""", t=seed.target_uuid, known=sorted(known), frontier=sorted(frontier))
        frontier = set()
        for r in rows:
            uuid = _require_id(r.get("uuid"), "derived episode uuid")
            area.derived[uuid] = _require_id(r.get("g"), "derived episode group_id")
            known.add(uuid)
            frontier.add(uuid)


async def _mark(graphiti, event_id: str, label: str, items: dict[str, str]) -> None:
    # Exact plain label: a str subclass with forged __eq__/__hash__ passes a
    # membership test and its __format__ is interpolated into the Cypher.
    if type(label) is not str or label not in {"edge","Entity","Episodic","Community"}:
        raise ValueError(f"bad label {label!r:.80}")
    _require_id(event_id, "event_id")
    if type(items) is not dict or len(items) > MAX_ROWS:
        raise ValueError("invalid quarantine items")
    if not items:
        return
    # The marker is "<event_id>:<cls>": a free-text cls could forge another
    # event's marker (or a newline in a log), so cls is a closed set of
    # exact plain strings (a subclass stored value reaches the driver).
    payload = []
    for u, c in dict.items(items):
        if type(c) is not str or c not in _CLASSES:
            raise ValueError(f"bad quarantine class {c!r:.80}")
        payload.append({"uuid": _require_id(u, "quarantine uuid"), "cls": c})
    payload.sort(key=lambda it: it["uuid"])
    strip = "[m IN coalesce(@V.erasure_quarantine,[]) WHERE NOT m IN $markers] + [$prefix + it.cls]"
    if label == "edge":
        cypher = ("UNWIND $items AS it MATCH ()-[x:RELATES_TO {uuid:it.uuid}]->() SET x.erasure_quarantine = "
                  + strip.replace("@V", "x"))
    else:
        cypher = (f"UNWIND $items AS it MATCH (x:{label} {{uuid:it.uuid}}) SET x.erasure_quarantine = "
                  + strip.replace("@V", "x"))
    await _execute(graphiti, cypher, items=payload, prefix=event_id + ":",
                   markers=_event_markers(event_id))


async def _load(graphiti, event_id: str) -> dict:
    _require_id(event_id, "event_id")
    rows = await _rows(graphiti, "MATCH (t:FractalErasure {event_id:$e}) RETURN properties(t) AS t", e=event_id)
    if not rows:
        raise LookupError(f"unknown erasure event {event_id!r:.80}")
    if len(rows) > 1 or type(rows[0].get("t")) is not dict:
        # Duplicate tombstones share one event_id: scoping the first copy
        # would publish an area for an identity that is not unique.
        raise ValueError(f"duplicate or malformed erasure event {event_id!r:.80}")
    return rows[0]["t"]


def _seed(t: dict) -> Seed:
    group = t.get("group_id")
    if group is None:
        group = ""
    elif group != "":
        _require_id(group, "seed group_id")
    valid_at = t.get("valid_at")
    valid_at = _valid_at("" if valid_at is None else valid_at)
    entities, edges = t.get("seed_entities"), t.get("seed_edges")
    return Seed(_require_id(t.get("target_uuid"), "seed target_uuid"), group, valid_at,
                [] if entities is None else _id_list(entities, "seed entities"),
                [] if edges is None else _id_list(edges, "seed edges"))


async def scope_erasure(graphiti, event_id: str) -> dict:
    """Phase 2: compute the area, purge pure derived objects, mark the rest, publish counts."""
    tomb = await _load(graphiti, event_id)
    if tomb.get("status") != "PENDING_SCOPE":
        return {"status": tomb.get("status"), "event_id": event_id, "counts": tomb.get("area_counts_json")}
    # Closed set of labels this code can scope: anything else (None,
    # lowercase, zero-width twin, unknown label) used to fall into the
    # empty-area branch and attest SCOPED with zero counts for an
    # object whose area was never computed (2026-12-16 probe).
    # Fail closed before the lease claim; the tombstone stays
    # PENDING_SCOPE for the owner to resolve.
    if type(tomb.get("target_label")) is not str \
            or tomb["target_label"] not in {"Episodic", "Entity", "Community"}:
        raise ValueError(
            f"invalid erasure target_label for event {event_id!r:.80}")
    # One scoper at a time: a lease (CAS on the tombstone) so a request, a retry and the background
    # sweep cannot compute and publish the same area twice. An abandoned lease expires.
    token = str(uuid4())
    # (the control lock comes first: a MATCH ... WHERE evaluated before the write lock would let
    # every concurrent caller pass the check)
    claimed = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        MATCH (t:FractalErasure {event_id:$e}) WHERE t.status='PENDING_SCOPE'
          AND (t.scope_lease IS NULL OR t.scope_lease_at < datetime() - duration('PT2M'))
        SET t.scope_lease=$tok, t.scope_lease_at=datetime() RETURN count(t) AS c""", e=event_id, tok=token)
    # True == 1 in Python: a dirty count cell must not claim the lease.
    if len(claimed) != 1 or type(claimed[0].get("c")) is not int or claimed[0]["c"] != 1:
        return {"status": "PENDING_SCOPE", "event_id": event_id, "counts": None, "scoping": "in_progress_elsewhere"}
    seed = _seed(tomb)
    area = await compute_area(graphiti, seed) if tomb.get("target_label") == "Episodic" else Area()

    # Persist the actual affected identities BEFORE any destructive operations.
    # This is not blocked_groups (which may contain temporary recovery holds).
    # Retrying after a partial purge retains the earlier footprint.
    affected_ids = sorted({seed.target_uuid} | set(seed.entities) | set(seed.edges)
                          | set(area.entities) | set(area.edges) | set(area.communities) | set(area.derived))
    affected_groups = sorted(g for g in {seed.group_id, *area.groups.values(), *area.derived.values()} if g)
    recorded = await _rows(graphiti, LOCK_ERASURE_CONTROL + """
        MATCH (t:FractalErasure {event_id:$e})
        WHERE t.status='PENDING_SCOPE' AND t.scope_lease=$tok
        SET t.scope_affected_ids = [id IN coalesce(t.scope_affected_ids,[]) WHERE NOT id IN $ids] + $ids,
            t.scope_affected_groups = [g IN coalesce(t.scope_affected_groups,[]) WHERE NOT g IN $groups] + $groups
        RETURN t.event_id AS event""", e=event_id, tok=token, ids=affected_ids, groups=affected_groups)
    if len(recorded) != 1 or recorded[0].get("event") != event_id:
        raise ErasureFenceChanged("erasure scope lease changed before recording affected identities")

    pure_edges = [u for u, c in area.edges.items() if c == "pure"]
    pure_entities = [u for u, c in area.entities.items() if c == "pure"]
    if pure_edges:
        await _execute(
            graphiti,
            "MATCH ()-[r:RELATES_TO]->() WHERE r.uuid IN $u DELETE r", u=pure_edges)
    if pure_entities:
        await _execute(graphiti, "MATCH (n:Entity) WHERE n.uuid IN $u DETACH DELETE n", u=pure_entities)
    await _mark(graphiti, event_id, "Entity", {u: c for u, c in area.entities.items() if c != "pure"})
    await _mark(graphiti, event_id, "edge", {u: c for u, c in area.edges.items() if c != "pure"})
    await _mark(graphiti, event_id, "Community", area.communities)
    await _mark(graphiti, event_id, "Episodic", {u: "derived" for u in area.derived})

    blocked = sorted(({seed.group_id} if (area.entities or area.edges or area.communities) else set())
                     | {area.groups[u] for u, c in {**area.entities, **area.edges, **area.communities}.items()
                        if c != "pure" and u in area.groups and area.groups[u]})
    counts = area.counts()
    counts["purged_entities"], counts["purged_edges"] = len(pure_entities), len(pure_edges)
    published = await _rows(graphiti,
        "MATCH (t:FractalErasure {event_id:$e}) WHERE t.scope_lease=$tok "
        "SET t.status='SCOPED', t.scoped_at=datetime(), t.scope_lease=null, "
        "t.scope_relation_version=CASE WHEN t.target_label='Episodic' THEN 1 ELSE null END, "
        "t.blocked_groups=$blocked, t.area_counts_json=$counts RETURN t.event_id AS event",
        e=event_id, blocked=blocked, counts=_json(counts), tok=token)
    if len(published) != 1 or published[0].get("event") != event_id:
        # Lease expired/stolen during a long scope: the publish matched no
        # tombstone, so reporting SCOPED would attest an area nobody owns.
        raise ErasureFenceChanged("erasure scope lease changed before publishing the area")
    return {"status": "SCOPED", "event_id": event_id, "counts": counts, "blocked_groups": blocked,
            "derived_groups": sorted(set(area.derived.values()))}


def _json(d: dict) -> str:
    import json
    return json.dumps(d, sort_keys=True)


async def scope_pending_erasures(graphiti) -> list[dict]:
    """Crash recovery: finish phase 2 for every tombstone still PENDING_SCOPE."""
    rows = await _rows(graphiti, "MATCH (t:FractalErasure {status:'PENDING_SCOPE'}) RETURN t.event_id AS e")
    # A dirty/duplicate event_id in recovery must stop the sweep loudly,
    # not scope the same event twice or a look-alike identity.
    raw_ids = [r.get("e") for r in rows]
    event_ids = _id_list(raw_ids, "pending event_ids")
    if len(event_ids) != len(raw_ids):
        raise ValueError("duplicate pending erasure event_id")
    out = [await scope_erasure(graphiti, e) for e in event_ids]
    from core.late_writes import contain_known_unsettled_writes, reopen_for_unsettled_writes
    await contain_known_unsettled_writes(graphiti)      # after a restart: what is known is contained,
    await reopen_for_unsettled_writes(graphiti)         # what is not known keeps its events open
    return out


# --- rebuild --------------------------------------------------------------------------------
async def _live_hashes(graphiti, group_id: str) -> set[str]:
    _require_id(group_id, "group_id")
    out: set[str] = set()
    for r in await _rows(graphiti, f"""
        MATCH (e:Episodic {{group_id:$g}}) WHERE {_live('e')}
        RETURN coalesce(e.content, e.episode_body, '') AS c""", g=group_id):
        out.update(token_hashes(r.get("c"), cap=100000))
    return out


MAX_CANDIDATES = 10_000


def _clean_candidates(raw) -> list[dict]:
    """Extractor output, exact: a dirty candidate can never confirm a stored
    statement, so it is dropped (the edge stays held) instead of crashing
    the rebuild after earlier events already committed."""
    if type(raw) not in (list, tuple):
        return []
    out = []
    # Base-class snapshot: a list subclass slice/__iter__ can invent
    # candidates a live source never stated.
    snapshot = list.__getitem__(raw, slice(0, MAX_CANDIDATES)) if type(raw) is list \
        else tuple.__getitem__(raw, slice(0, MAX_CANDIDATES))
    for c in snapshot:
        if type(c) is not dict:
            continue
        if _inert_id(dict.get(c, "source")) is None or _inert_id(dict.get(c, "target")) is None:
            continue
        fact = dict.get(c, "fact")
        if type(fact) is not str or len(fact) > 100_000:
            continue  # oversized fact: held, never compared/scanned unbounded
        name = dict.get(c, "name")
        digest = dict.get(c, "input_sha256")
        out.append({"source": dict.get(c, "source"), "target": dict.get(c, "target"), "fact": fact,
                    "name": name if type(name) is str and len(name) <= 512 else None,
                    "input_sha256": digest if type(digest) is str and len(digest) <= 128 else "unknown"})
    return out


def confirms(stored: str | None, stated: str | None) -> bool:
    """A live source confirms the stored statement only if it states it *exactly*.

    Byte-for-byte: case, punctuation, signs (``-5``, the U+2212 minus and ``5`` are three different
    statements), negation and every other wording difference all count. Nothing is normalized or
    scored: a reworded or opposite statement is a different claim under an old UUID and is left to
    reconciliation.
    """
    # Exact plain strings only: a str subclass __eq__ can "confirm" an
    # opposite statement; stored characters are what was stated.
    return type(stored) is str and type(stated) is str and stored == stated


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


def graphiti_edge_extractor(graphiti):
    """Production extractor: Graphiti's own extract_edges on ONE live episode.

    The input is exactly the episode text plus the names of the entities it mentions, with no
    previous episodes, so it cannot contain text of an erased episode. Returns
    ``[{"source": uuid, "target": uuid, "name": relation type, "fact": str, "input_sha256": str}]``.
    Direction (source -> target) and relation name are part of what a fact states and are matched on.
    """
    from graphiti_core.nodes import EntityNode, EpisodicNode
    from graphiti_core.utils.maintenance.edge_operations import extract_edges

    async def extract(episode_uuid: str) -> list[dict]:
        _require_id(episode_uuid, "episode_uuid")
        episode = await EpisodicNode.get_by_uuid(graphiti.driver, episode_uuid)
        mentioned = _id_list([r.get("u") for r in await _rows(
            graphiti, "MATCH (:Episodic {uuid:$e})-[:MENTIONS]->(n:Entity) RETURN n.uuid AS u",
            e=episode_uuid)], "mentioned entities")
        nodes = await EntityNode.get_by_uuids(graphiti.driver, mentioned)
        edges = await extract_edges(graphiti.clients, episode, nodes, [], {("Entity", "Entity"): []}, episode.group_id)
        content = episode.content if type(episode.content) is str else ""
        names = sorted(n.name for n in nodes if type(n.name) is str and len(n.name) <= 512)
        digest = _sha(content[:1_000_000] + "|" + "|".join(names[:10_000]))
        plain_edges = list.__getitem__(edges, slice(0, MAX_CANDIDATES)) if type(edges) is list else []
        return [{"source": e.source_node_uuid, "target": e.target_node_uuid, "name": e.name, "fact": e.fact,
                 "input_sha256": digest}
                for e in plain_edges]

    return extract


async def rebuild_area(graphiti, event_id: str | None = None, *, extractor=None) -> dict:
    """Re-derive or delete what open erasures marked; reopen objects only with such evidence.

    * edges (exposed/mixed): all live source episodes are found and ALL are consulted. The edge reopens
      under its old UUID only if at least one live source states the STORED statement exactly (same
      direction, same relation name, identical text: case, punctuation, signs and negation included).
      The text is never rewritten. A reworded, opposite or merely similar statement, an ambiguous
      one, a fact only in the reverse direction, or a fact the extraction skipped leaves the edge
      restricted for reconciliation; it is NOT deleted (a skipped fact cannot be told from an
      unsupported one). Deletion is only for an edge with no live source at all. Without an extractor
      edges stay hidden.
    * entities (exposed/mixed): no live source mentions them -> deleted; otherwise the summary is
      rebuilt from the facts of its incident edges once every incident edge is clean or re-derived.
    * communities carry erased text that cannot be separated without a model: they stay hidden.
    * derived episodes (chat, summaries, L3, any group): never reopened here (owner decision).
    The group's write pause lasts while any Graphiti-derived object remains marked. All commits
    require an unchanged erasure revision (ErasureFenceChanged otherwise; nothing is reopened).

    Dirty rows fail closed per object: an edge/entity whose identity, group or
    source list cannot be read exactly is held, never purged as "unsupported"
    and never reopened. Live-source, mention-count and incident-edge reads are
    batched (one query per event, not one per object).
    """
    if event_id is not None:
        _require_id(event_id, "event_id")
    if extractor is not None:
        try:
            extractor_callable = callable(extractor)
        except BaseException:
            # A hostile metaclass __call__ property must not kill the
            # rebuild (or leak its message) during mere classification.
            extractor_callable = False
        if not extractor_callable:
            raise TypeError("extractor must be callable or None")
    summary = {"re_extracted_edges": 0, "purged_unsupported_edges": 0, "purged_unsupported_entities": 0,
               "rebuilt_entities": 0, "held_edges": 0, "held_unmatched_edges": 0, "held_reworded_edges": 0,
               "held_entities": 0, "held_communities": 0, "held_for_missing_extractor": 0,
               "owner_decision_needed": 0, "held_for_recall_claim": 0}
    all_open = await _rows(graphiti, f"MATCH (t:FractalErasure) WHERE t.status IN {OPEN_STATUSES} "
                                     "RETURN t.event_id AS e, t.group_id AS g, t.token_hashes AS h, t.status AS s")
    seen_events: set[str] = set()
    for o in all_open:
        _require_id(o.get("e"), "open event_id")
        if o["e"] in seen_events:
            raise ValueError(f"duplicate open erasure event {o['e']!r:.80}")
        seen_events.add(o["e"])
    if event_id is not None:
        # One named event and nothing else: an unknown or closed id returns before any write, and a
        # valid id never scopes, clears or rewrites another event.
        target = [o for o in all_open if o["e"] == event_id]
        if not target:
            return {**summary, "status": "unknown_or_closed_event", "event_id": event_id}
        if target[0].get("s") == "PENDING_SCOPE":
            await scope_erasure(graphiti, event_id)
        opens = target
    else:
        await scope_pending_erasures(graphiti)
        opens = await _rows(graphiti, f"MATCH (t:FractalErasure) WHERE t.status IN {OPEN_STATUSES} "
                                      "RETURN t.event_id AS e, t.group_id AS g, t.token_hashes AS h")
        opens = [o for o in opens if _inert_id(o.get("e")) is not None]
        if len({o["e"] for o in opens}) != len(opens):
            raise ValueError("duplicate open erasure event")
    rev0, _ = await read_erasure_state(graphiti)
    # screen hashes of every open event are read (never written) so the post-check is as strict as possible;
    # non-string cells can never match a hash, and the per-event scan is capped (post-check only, never the basis)
    erased_hashes: set[str] = set()
    for o in all_open:
        hashes = o.get("h")
        if type(hashes) in (list, tuple):
            erased_hashes.update(h for h in hashes[:100_000] if type(h) is str and len(h) <= 64)
    live_cache: dict[str, set[str]] = {}

    async def dirty(text: str, group: str) -> bool:     # post-check only, never the basis
        if group not in live_cache:
            live_cache[group] = await _live_hashes(graphiti, group)
        return bool((set(token_hashes(text, cap=100000)) & erased_hashes) - live_cache[group])

    def one_count(rows: list[dict], what: str) -> int:
        if len(rows) != 1:
            raise ValueError(f"invalid {what} aggregate: {len(rows)} rows")
        return _count(rows[0].get("n"), what)

    for ev in [o["e"] for o in opens]:
        # A temporary read hold is not evidence that the underlying episodes
        # are gone. Do not purge or rebuild from that incomplete source set.
        holds = await _rows(graphiti, f"""
            MATCH (t:FractalErasure {{event_id:$e}})
            MATCH (c:FractalIngestClaim) WHERE {active_recall_claim()}
              AND {ingest_crosses_erasure()}
            RETURN count(c) AS n""", e=ev)
        if one_count(holds, "recall claim hold"):
            summary["held_for_recall_claim"] += 1
            continue
        prefix = ev + ":"
        marked = lambda x: f"any(m IN coalesce({x}.erasure_quarantine,[]) WHERE m IN $marks)"  # noqa: E731
        raw_edges = await _rows(graphiti, f"""
            MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity) WHERE {marked('r')}
            RETURN r.uuid AS uuid, r.group_id AS g, r.fact AS fact, r.name AS name,
                   coalesce(r.episodes,[]) AS episodes, s.uuid AS s, t.uuid AS t""", marks=_event_markers(ev))
        raw_ents = await _rows(graphiti, f"""
            MATCH (n:Entity) WHERE {marked('n')}
            RETURN n.uuid AS uuid, n.group_id AS g, n.name AS name""", marks=_event_markers(ev))
        comms = await _rows(graphiti, f"MATCH (n:Community) WHERE {marked('n')} RETURN count(n) AS n", marks=_event_markers(ev))
        derived = await _rows(graphiti, f"MATCH (n:Episodic) WHERE {marked('n')} RETURN count(n) AS n", marks=_event_markers(ev))
        summary["owner_decision_needed"] += one_count(derived, "derived episodes")
        summary["held_communities"] += one_count(comms, "communities")

        # Exact identities only, duplicates counted once: a dirty or repeated
        # row is held, never purged twice or attested twice in the summary.
        edges: list[dict] = []
        held_edge_ids: set[str] = set()
        seen_edges: set[str] = set()
        for r in raw_edges:
            uuid = _inert_id(r.get("uuid"))
            if uuid is None or uuid in seen_edges:
                if uuid is not None:
                    held_edge_ids.add(uuid)
                summary["held_unmatched_edges"] += 1
                continue
            seen_edges.add(uuid)
            try:
                episodes = _id_list(r.get("episodes"), "edge episodes")
            except ValueError:
                episodes = None        # unreadable source list: held below, not "unsupported"
            edges.append({"uuid": uuid, "g": _inert_id(r.get("g")), "fact": r.get("fact"),
                          "name": r.get("name") if type(r.get("name")) is str else None,
                          "episodes": episodes, "s": _inert_id(r.get("s")), "t": _inert_id(r.get("t"))})

        # One live-source query for every edge of the event (was one per edge).
        wanted = sorted({u for r in edges if r["episodes"] for u in r["episodes"]})
        live_set: set[str] = set()
        if wanted:
            live_set = {_require_id(r.get("u"), "live source uuid") for r in await _rows(
                graphiti, "MATCH (e:Episodic) WHERE e.uuid IN $u AND NOT "
                + blocked_node("e") + " RETURN e.uuid AS u", u=wanted)}

        extracted_cache: dict[str, list[dict]] = {}
        purge_edges, cleared_edges = [], []
        pending: list[tuple[dict, list[str]]] = []
        for r in edges:
            if r["episodes"] is None or r["g"] is None or r["s"] is None or r["t"] is None:
                held_edge_ids.add(r["uuid"]); summary["held_unmatched_edges"] += 1
                continue
            live = [u for u in r["episodes"] if u in live_set]       # keep the edge's own source order
            if not live:
                purge_edges.append(r["uuid"])            # no live source exists that could support it
                continue
            if extractor is None:
                held_edge_ids.add(r["uuid"]); summary["held_for_missing_extractor"] += 1
                continue
            pending.append((r, live))
        # Consult EVERY live source of every edge before any decision about any edge.
        for _, live in pending:
            for ep in live:
                if ep not in extracted_cache:
                    # A hung/raising extractor must hold its edges, not
                    # hang or crash the whole rebuild (other events and
                    # the summary still complete; nothing reopens).
                    # The sync call is evaluated separately: bounded_await
                    # only converts BaseException inside the awaitable, so
                    # a sync KeyboardInterrupt/SystemExit/custom raise (or
                    # a forged sync CancelledError) escaped verbatim with
                    # its message. No await point exists during the sync
                    # call, so none of these can be genuine outer
                    # cancellation. bounded_await: a cancel-swallowing
                    # extractor returning late candidates could clear
                    # (reopen) an edge on forged re-derivation evidence.
                    try:
                        awaitable = extractor(ep)
                    except BaseException:
                        extracted_cache[ep] = []
                        continue
                    try:
                        extracted_cache[ep] = _clean_candidates(
                            await bounded_await(awaitable, _EXTRACTOR_TIMEOUT))
                    except asyncio.CancelledError:
                        # bounded_await already converts an extractor's
                        # self-cancellation to RuntimeError; a CancelledError
                        # here is genuine outer cancellation of the rebuild
                        # and must not be swallowed into a hold that then
                        # continues towards purge/commit writes.
                        raise
                    except Exception:
                        extracted_cache[ep] = []

        def candidates(ep: str, r: dict) -> list[dict]:
            """Facts a source states for exactly this edge: same direction and same relation name."""
            return [c for c in extracted_cache[ep]
                    if c["source"] == r["s"] and c["target"] == r["t"]
                    and (r["name"] is None or c.get("name") in (None, r["name"]))]

        for r, live in pending:
            stated = [(ep, c) for ep in live for c in candidates(ep, r)]   # ALL live sources, same direction and name
            if not stated:                                # no source states anything for this edge
                held_edge_ids.add(r["uuid"]); summary["held_unmatched_edges"] += 1
                continue
            hit = next(((ep, c) for ep, c in stated if confirms(r["fact"], c["fact"])), None)
            if hit is None:                               # similar, reworded or opposite is not confirmation
                held_edge_ids.add(r["uuid"]); summary["held_reworded_edges"] += 1
                continue
            ep, item = hit
            if await dirty(item["fact"], r["g"]):
                held_edge_ids.add(r["uuid"])              # post-check only: the confirmed text carries erased tokens
                continue
            cleared_edges.append({"uuid": r["uuid"], "fact": r["fact"], "evidence":
                                  f"{ev}:re_extracted:rev{rev0}:in{item['input_sha256']}:out{_sha(item['fact'])}"
                                  f":src{len(live)}:via{ep[:8]}"})
        summary["held_edges"] += len(held_edge_ids)
        fact_of = {c["uuid"]: c["fact"] for c in cleared_edges}
        gone_edges = set(purge_edges)

        ents: list[dict] = []
        seen_ents: set[str] = set()
        for r in raw_ents:
            uuid = _inert_id(r.get("uuid"))
            if uuid is None or uuid in seen_ents or _inert_id(r.get("g")) is None \
                    or (r.get("name") is not None and type(r.get("name")) is not str):
                summary["held_entities"] += 1
                continue
            seen_ents.add(uuid)
            ents.append({"uuid": uuid, "g": r["g"], "name": r.get("name")})

        # Batched mention counts and incident edges (was two queries per entity).
        mention_counts: dict[str, int] = {}
        incident_of: dict[str, list[dict]] = {r["uuid"]: [] for r in ents}
        if ents:
            ids = [r["uuid"] for r in ents]
            for row in await _rows(graphiti,
                                   "UNWIND $ids AS id MATCH (n:Entity {uuid:id}) "
                                   "OPTIONAL MATCH (e:Episodic)-[:MENTIONS]->(n) WHERE NOT "
                                   + blocked_node("e") + " RETURN id AS uuid, count(e) AS c", ids=ids):
                mention_counts[_require_id(row.get("uuid"), "entity uuid")] = _count(row.get("c"), "mentions")
            for row in await _rows(graphiti, """
                MATCH (a:Entity)-[r:RELATES_TO]-(:Entity) WHERE a.uuid IN $ids
                RETURN a.uuid AS owner, r.uuid AS uuid, r.fact AS fact,
                       size(coalesce(r.erasure_quarantine,[])) AS marks,
                       toString(r.created_at) AS ts ORDER BY owner, ts""", ids=ids):
                owner = _inert_id(row.get("owner"))
                if owner in incident_of:
                    incident_of[owner].append(row)

        purge_entities, clear_ents = [], []
        for r in ents:
            if r["uuid"] not in mention_counts:
                summary["held_entities"] += 1            # count unknown: never purge on a missing row
                continue
            if not mention_counts[r["uuid"]]:
                purge_entities.append(r["uuid"])
                continue
            incident = [e for e in incident_of[r["uuid"]] if _inert_id(e.get("uuid")) not in gone_edges]
            # A dirty incident row (identity or mark count) is treated as still
            # marked: the summary must not be rebuilt over an unreadable edge.
            if any(_inert_id(e.get("uuid")) is None
                   or type(e.get("marks")) is not int or e["marks"] < 0
                   or (e["marks"] > 0 and e["uuid"] not in fact_of) for e in incident):
                summary["held_entities"] += 1            # an incident edge is not clean yet
                continue
            facts = list(dict.fromkeys(fact_of.get(e["uuid"], e["fact"]) for e in incident
                                       if type(fact_of.get(e["uuid"], e["fact"])) is str
                                       and fact_of.get(e["uuid"], e["fact"])))
            text = "\n".join(facts) if facts else (r["name"] or "")
            if await dirty(text, r["g"]):
                summary["held_entities"] += 1
                continue
            clear_ents.append({"uuid": r["uuid"], "summary": text, "evidence":
                               f"{ev}:rebuilt_from_clean_edges:rev{rev0}:{_sha(text)}:{len(incident)}"})
        summary["re_extracted_edges"] += len(cleared_edges)
        summary["purged_unsupported_edges"] += len(purge_edges)
        summary["purged_unsupported_entities"] += len(purge_entities)
        summary["rebuilt_entities"] += len(clear_ents)

        await _checkpoint("after_screen")      # a re-erasure here must stop every commit below
        await _purge(graphiti, rev0, "edge", purge_edges)
        await _purge(graphiti, rev0, "Entity", purge_entities)
        await _commit(graphiti, rev0, prefix, "edge", cleared_edges)
        await _commit(graphiti, rev0, prefix, "Entity", clear_ents)

        await _checkpoint("before_close")      # a late write may be registered right here
        await _close_event(graphiti, ev, prefix, one_count(derived, "derived episodes"))
    return summary


async def _close_event(graphiti, event_id: str, prefix: str, owner_decisions: int | None = None) -> str:
    """Decide RESOLVED vs SCOPED in ONE statement, under the same lock mark_late_write uses.

    Counting the remaining marks and writing the status must not be separate steps: a late write
    registered between them would be marked (and its group paused) only to be declared RESOLVED
    right after, from a count that no longer holds. Here the count and the decision are one
    serialized unit; a late write that comes after finds a RESOLVED event and reopens it.
    An event also stays open while a write that crossed it has an unsettled outcome (its objects
    are unknown, so nothing can be marked): see core/late_writes.py."""
    _require_id(event_id, "event_id")
    if type(prefix) is not str or prefix != event_id + ":":
        # Counting another event's marks would close this event on a count
        # that never described it.
        raise ValueError("prefix must be the event's own marker prefix")
    if owner_decisions is not None:
        _count(owner_decisions, "owner decisions")
    marked = "any(m IN coalesce({x}.erasure_quarantine,[]) WHERE m IN $marks)"
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + f"""
        MATCH (t:FractalErasure {{event_id:$e}})
        OPTIONAL MATCH (n:Entity|Community) WHERE {marked.format(x='n')}
        WITH t, collect(DISTINCT n.group_id) AS g1
        OPTIONAL MATCH ()-[r:RELATES_TO]->() WHERE {marked.format(x='r')}
        WITH t, g1, collect(DISTINCT r.group_id) AS g2
        OPTIONAL MATCH (c:FractalIngestClaim) WHERE {UNSETTLED_INGEST}
          AND {ingest_crosses_erasure()}
        WITH t, g1, g2, collect(DISTINCT c.group_id) AS g3
        OPTIONAL MATCH (a:FractalChatWriteAttempt) WHERE {UNSETTLED_CHAT} AND coalesce(a.erasure_revision,0) < t.revision
        WITH t, g1, g2, g3, collect(DISTINCT a.group_id) AS g4
        WITH t, [g IN g1 + g2 + g3 + g4 WHERE g IS NOT NULL] AS gs
        UNWIND CASE WHEN size(gs)=0 THEN [null] ELSE gs END AS g
        WITH t, collect(DISTINCT g) AS groups
        SET t.blocked_groups = groups,
            t.status = CASE WHEN size(groups)=0 THEN 'RESOLVED' ELSE 'SCOPED' END,
            t.resolved_at = CASE WHEN size(groups)=0 THEN datetime() ELSE null END,
            t.owner_decision_needed = coalesce($d, t.owner_decision_needed)
        RETURN t.status AS status""", e=event_id, marks=_event_markers(event_id),
        d=owner_decisions)
    if len(rows) != 1 or rows[0].get("status") not in ("RESOLVED", "SCOPED"):
        raise ValueError(f"invalid close result for erasure event {event_id!r:.80}")
    return rows[0]["status"]


def _fenced_count(result, expected: int) -> None:
    # Sync surface, no await point: a hostile records property,
    # __class__ or record.get raised BaseException with its secret
    # verbatim past every caller's except Exception (probed
    # 2026-12-17, HOLES=13/22). An unreadable fence attests no
    # count, so refuse cleanly with the same fence message.
    try:
        records = getattr(result, "records", None)
        if type(records) not in (list, tuple) or len(records) != 1:
            raise ErasureFenceChanged("erasure revision changed during rebuild; nothing was reopened")
        record = records[0]
        # dict subclass get/__getitem__ can forge the fenced count over a stored
        # mismatch; the real driver Record is not a dict and keeps its get.
        # Classify by real type: isinstance() consults __class__, and a
        # __class__=dict spoof reached dict.get and crashed raw.
        value = dict.get(record, "n") if issubclass(type(record), dict) \
            else getattr(record, "get", lambda k: None)("n")
    except BaseException:  # noqa: BLE001 - see above; also converts a
        # forged ErasureFenceChanged(secret) from record.get to the
        # same clean message, so it cannot ride through.
        raise ErasureFenceChanged(
            "erasure revision changed during rebuild; nothing was reopened") from None
    if type(value) is not int or value != expected:
        raise ErasureFenceChanged("erasure revision changed during rebuild; nothing was reopened")


async def _purge(graphiti, rev: int, label: str, ids: list[str]) -> None:
    """Delete derived objects no live source supports; fenced like every rebuild commit."""
    if type(label) is not str or label not in ("edge", "Entity"):
        raise ValueError(f"bad label {label!r:.80}")
    _count(rev, "erasure revision")
    ids = _id_list(ids, "purge ids")
    if not ids:
        return
    match = ("OPTIONAL MATCH ()-[x:RELATES_TO {uuid:id}]->()" if label == "edge"
             else "OPTIONAL MATCH (x:Entity {uuid:id})")
    delete = "DELETE x" if label == "edge" else "DETACH DELETE x"
    result = await _execute(
        graphiti,
        LOCK_ERASURE_CONTROL + " WHERE coalesce(gate.revision,0) = $rev UNWIND $ids AS id "
        + match + " WITH id, x " + delete + " RETURN count(id) AS n", rev=rev, ids=ids)
    _fenced_count(result, len(ids))


async def _commit(graphiti, rev: int, prefix: str, label: str, items: list[dict]) -> None:
    if type(label) is not str or label not in ("edge", "Entity"):
        raise ValueError(f"bad label {label!r:.80}")
    _count(rev, "erasure revision")
    if type(prefix) is not str or not prefix.endswith(":") or _inert_id(prefix[:-1]) is None:
        raise ValueError("invalid marker prefix")
    if type(items) not in (list, tuple) or len(items) > MAX_ROWS:
        raise ValueError("invalid commit items")
    seen: set[str] = set()
    items = list.__getitem__(items, slice(None)) if type(items) is list else tuple.__getitem__(items, slice(None))
    for it in items:
        if type(it) is not dict or _inert_id(it.get("uuid")) is None or it["uuid"] in seen \
                or type(it.get("evidence")) is not str \
                or type(it.get("fact" if label == "edge" else "summary")) is not str:
            raise ValueError("invalid commit item")
        seen.add(it["uuid"])
    if not items:
        return
    ev_expr = "x.erasure_quarantine = [m IN coalesce(x.erasure_quarantine,[]) WHERE NOT m IN $markers], " \
              "x.erasure_evidence = coalesce(x.erasure_evidence,[]) + [it.evidence]"
    if label == "edge":
        match, extra = "MATCH ()-[x:RELATES_TO {uuid:it.uuid}]->()", ", x.fact = it.fact"
    else:
        match, extra = "MATCH (x:Entity {uuid:it.uuid})", ", x.summary = it.summary"
    result = await _execute(
        graphiti,
        LOCK_ERASURE_CONTROL + " WHERE coalesce(gate.revision,0) = $rev UNWIND $items AS it "
        + match + " SET " + ev_expr + extra + " RETURN count(it) AS n",
        rev=rev, items=list(items), markers=_event_markers(prefix[:-1]))
    _fenced_count(result, len(items))


async def mark_late_write(graphiti, group_id: str | None, since_revision: int, episode_uuids: list[str],
                          *, any_group: bool = False, ingest_claim_key: str | None = None) -> dict:
    """Contain objects of a write that was already in flight when an erasure happened.

    add_episode reads its context, calls the model and writes its derived objects in one long
    call; an erasure that lands meanwhile cannot have scoped objects that did not exist yet.
    Every entity/edge derived from the given episodes is marked as exposed to the relevant
    erasures. For a durable ingest claim the same relation predicate as recovery and diagnostics
    selects only RELATED events (UNKNOWN retains the claim's hold without making speculative
    marks). Other callers retain the same-group fence or global chat fence. The episodes are
    isolated until reconciliation, and marked events are reopened (including RESOLVED).

    ONE statement under the erasure control lock: registration is serialized against
    _close_event(), so the event is never closed on a count that predates this write.
    """
    # any_group="false" is truthy: it would widen a scoped containment to
    # every group. A bare-string episode_uuids is one id, not a list of ids.
    if type(any_group) is not bool:
        raise TypeError("any_group must be a bool")
    _count(since_revision, "since_revision")
    if ingest_claim_key is not None:
        _require_id(ingest_claim_key, "ingest_claim_key")
    episode_uuids = _id_list(episode_uuids, "episode_uuids")
    if not episode_uuids:
        return {"marked": 0, "events": []}
    # A scoped containment without its group would match no claim/event
    # and report marked=0 as if contained. Only the explicit global chat
    # mode (any_group, no ingest claim) may omit the group. A look-alike
    # group would be recorded in blocked_groups while the real group,
    # the one actually written, stayed unpaused.
    if ingest_claim_key is not None or not any_group or group_id is not None:
        _require_id(group_id, "group_id")
    event_match = (
        "MATCH (c:FractalIngestClaim {claim_key:$ingest_claim_key}) WHERE c.group_id=$g "
        "MATCH (t:FractalErasure) WHERE " + ingest_erasure_relation() + " = 'RELATED' "
        if ingest_claim_key is not None else
        "MATCH (t:FractalErasure) WHERE t.revision > $r AND ($any OR t.group_id = $g) "
    )
    rows = await _rows(graphiti, LOCK_ERASURE_CONTROL + event_match + """
        WITH gate, collect(t) AS tombs WHERE size(tombs) > 0
        OPTIONAL MATCH (e:Episodic) WHERE e.uuid IN $u
        WITH gate, tombs, collect(DISTINCT e) AS eps
        OPTIONAL MATCH (e2:Episodic)-[:MENTIONS]->(n:Entity) WHERE e2.uuid IN $u
        WITH gate, tombs, eps, collect(DISTINCT n) AS ents
        OPTIONAL MATCH ()-[r:RELATES_TO]->()
          WHERE r.group_id = coalesce($g, r.group_id)
            AND (any(x IN coalesce(r.episodes,[]) WHERE x IN $u)
                 OR any(e IN eps WHERE r.uuid IN coalesce(e.entity_edges,[])))
        WITH gate, tombs, eps, ents, collect(DISTINCT r) AS rels
        OPTIONAL MATCH (cm:Community)-[:HAS_MEMBER]->(member:Entity)
          WHERE member IN ents
        WITH gate, tombs, eps, ents, rels, collect(DISTINCT cm) AS communities
        FOREACH (e IN eps | SET e.erasure_quarantined = true)
        FOREACH (t IN tombs |
          FOREACH (n IN ents | SET n.erasure_quarantine =
            [m IN coalesce(n.erasure_quarantine,[]) WHERE NOT m IN [t.event_id + ':pure', t.event_id + ':mixed', t.event_id + ':exposed', t.event_id + ':derived']] + [t.event_id + ':exposed'])
          FOREACH (r IN rels | SET r.erasure_quarantine =
            [m IN coalesce(r.erasure_quarantine,[]) WHERE NOT m IN [t.event_id + ':pure', t.event_id + ':mixed', t.event_id + ':exposed', t.event_id + ':derived']] + [t.event_id + ':exposed'])
          FOREACH (cm IN communities | SET cm.erasure_quarantine =
            [m IN coalesce(cm.erasure_quarantine,[]) WHERE NOT m IN [t.event_id + ':pure', t.event_id + ':mixed', t.event_id + ':exposed', t.event_id + ':derived']] + [t.event_id + ':exposed'])
          SET t.blocked_groups = [x IN coalesce(t.blocked_groups,[]) WHERE x <> coalesce($g, '')]
                                 + CASE WHEN $g IS NULL THEN [] ELSE [$g] END,
              t.status = CASE WHEN t.status = 'PENDING_SCOPE' THEN 'PENDING_SCOPE' ELSE 'SCOPED' END,
              t.resolved_at = null,
              t.late_writes = coalesce(t.late_writes,0) + 1)
        RETURN size(ents) + size(rels) + size(communities) AS marked, [t IN tombs | t.event_id] AS events""",
        r=since_revision, g=group_id, any=any_group, u=episode_uuids, ingest_claim_key=ingest_claim_key)
    if not rows:
        return {"marked": 0, "events": []}
    if len(rows) != 1:
        raise ValueError("invalid late-write containment result")
    return {"marked": _count(rows[0].get("marked"), "marked"),
            "events": _id_list(rows[0].get("events"), "marked events")}
