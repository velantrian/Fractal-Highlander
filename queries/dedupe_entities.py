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
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List

from core.access_gate import _SKELETON, _SKELETON_UPPER, _identity_key
from core.driver_bounds import bounded_await
from core.graphiti_client import get_graphiti_client
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    normalize_entity_name,
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    safe_stderr_print,
)

logger = logging.getLogger(__name__)


def _real_isinstance(value, types) -> bool:
    # isinstance() consults a hostile __class__ property, which can
    # raise KeyboardInterrupt/SystemExit(secret) verbatim, and a
    # spoofed __class__=bool/dict attests a type the value does not
    # have (2026-12-17 probe, 11/14: spoofed dry_run even passed).
    # type() never consults __class__; honest subclasses still pass.
    return issubclass(type(value), types)


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 25/25) escaped verbatim
    # with its message -- losing the fetch_entities result at the
    # skipped-rows warning, aborting merge_entity_properties before
    # its write, aborting deduplicate_entities before any merge, and
    # masking main()'s dry-run report / apply-disabled refusal. Same
    # guard as core.embeddings/core.graphiti_client/api.jobs. The
    # logger call itself is sync with no await point, so no genuine
    # cancellation is swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass

# Same-script twins, case-preserving (mirror of queries/dedupe.py):
# l/I/i read as 1, O/o as 0. Case still separates namespaces, so
# "Personal"/"personal" stay two scopes; homoglyph/same-script twin
# scopes ("log1"/"logl", "ace"/Cyrillic "асе") are one scope named
# twice and must not hide real duplicates from grouping.
_GROUP_SAME_SCRIPT = str.maketrans({"l": "1", "I": "1", "i": "1",
                                   "O": "0", "o": "0"})


def _group_key(group_id: str) -> str:
    return group_id.translate(_SKELETON_UPPER) \
        .translate(_SKELETON).translate(_GROUP_SAME_SCRIPT)


_INVISIBLE_CATS = ("Cc", "Cf", "Cs", "Zl", "Zp", "Me", "Cn", "Co")
# Blank glyphs with visible categories (So/Lo/Mn): they render as nothing,
# so "owner" + one of these is a visually identical twin namespace/uuid
# that hides real duplicates from grouping.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas render as nothing after a base letter: "u1" + U+A9C0 minted
# an invisible twin uuid/namespace beside the honest one, hiding real
# duplicates from grouping. Visible Mc vowel signs stay legitimate.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# Whole central twin registries, as the closed modules apply them.
# _clean_label once checked only separator+dot, so colon/pipe/box/
# path/bracket/backslash/non-ASCII-digit twins minted parallel
# group_id namespaces; _clean checked none, so tags "a-x"/"a\u2010x"/
# "a\u2236x" stayed three different tags. Honest ASCII delimiters
# (- _ . : | ') stay legal in labels/tags.
_LABEL_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | _MC_VIRAMAS
)


def _has_twin(text: str) -> bool:
    # Edge dot twins too: the central predicate's Catalan exception
    # waves "shell\u00b7" through (empty neighbour), yet it renders
    # as the forbidden "shell" with a dot.
    return (any(ch in _LABEL_TWINS for ch in text)
            or (text and (text[0] in IDENTIFIER_DOT_LOOKALIKES
                          or text[-1] in IDENTIFIER_DOT_LOOKALIKES))
            or has_identifier_dot_lookalike(text)
            or has_non_ascii_decimal_digit(text))


def _has_invisible(text: str) -> bool:
    return any(
        unicodedata.category(ch) in _INVISIBLE_CATS
        or ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or "\ufe00" <= ch <= "\ufe0f"
        or "\U000e0100" <= ch <= "\U000e01ef"
        for ch in text
    )


def _has_visible_base(text: str) -> bool:
    """True when some character actually renders as identity (L/N/So).

    Blank glyphs are excluded first: U+2800/U+FFFC are So but invisible,
    so an invisible-only uuid must not attest as a real entity. Currency/
    math/modifier symbols alone ("$", "+") are punctuation-grade phantoms,
    not an identity; "$100" and emoji (So) stay legitimate.
    """
    return any(
        ch not in _BLANK_GLYPHS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )


def _exact_items(value):
    """Snapshot an exact list/tuple via the base class, else None.

    A list subclass __iter__/__len__ used to invent entities, driver
    records and tags that were never stored, and hide the real ones.
    """
    if type(value) is list:
        return list.__getitem__(value, slice(None))
    if type(value) is tuple:
        return list(tuple.__getitem__(value, slice(None)))
    return None


def _record_get(record, key):
    """Read a driver row without trusting dict-subclass overrides."""
    if _real_isinstance(record, dict):
        return dict.__getitem__(record, key)
    try:
        return record[key]
    except (KeyError, TypeError):
        raise
    except BaseException as exc:  # noqa: BLE001 - sync read, no await
        # A hostile row __getitem__ raising KeyboardInterrupt(secret)
        # escaped _rows' except Exception and _result_count verbatim.
        raise TypeError("driver record is unreadable") from None


# Longest legitimate dedupe driver budget; a module constant so tests
# can shrink it instead of waiting out the real bound.
_DRIVER_TIMEOUT_S = 180.0


async def _execute(driver, query, **params):
    """Bounded driver call: a hung driver must not hang dedupe forever.

    bounded_await, not wait_for (2026-12-16 probe): a driver swallowing
    CancelledError attested a FORGED result after the budget -- and
    _execute also carries the merge/delete counts, so a forged count
    could attest a mutation that never landed in time -- while a
    swallowing loop hung wait_for 10x past the budget. The abandoned
    call is discarded, never attested; a timed-out mutation is
    "unknown, reconcile", not "did not happen".
    """
    return await bounded_await(
        driver.execute_query(query, **params), _DRIVER_TIMEOUT_S)


def _require_group_id(group_id) -> str:
    """Every mutation/read of one entity is namespace-scoped.

    A bare uuid matches the same-uuid copy in every group; an
    unscoped helper would merge/soft-delete across namespaces.
    No clean group_id, no operation.
    """
    return _clean_label(group_id, "group_id")


def _result_count(result, field: str) -> int:
    """One attested count from a mutation result, or raise.

    A merge that never reads the driver result attests success for
    a write that may have matched nothing (missing master) or
    matched several same-uuid copies.
    """
    records = _exact_items(getattr(result, "records", None))
    if records is None or len(records) != 1:
        raise RuntimeError(f"driver returned no attested {field} count")
    try:
        value = _record_get(records[0], field)
    except (KeyError, TypeError) as exc:
        raise RuntimeError(f"driver returned no attested {field} count") from exc
    if type(value) is not int or not 0 <= value <= MAX_ENTITIES:
        raise RuntimeError(f"driver returned an inconsistent {field} count")
    return value


def _clean(value, *, max_len: int = 512) -> str | None:
    """Clean single-line id/label or None (dirty records are skipped, never merged).

    Exact plain str only: a LyingStr strip() used to write the tag it
    invented ("clean") instead of the dirty characters it stored, and
    an IterStr __iter__ hid Cf characters from the category scan.
    Raw length is capped before stripping so padding shells are refused
    instead of copied whole.
    """
    if type(value) is not str or len(value) > max_len + 64:
        return None
    cleaned = value.strip()
    if (
        not cleaned
        or len(cleaned) > max_len
        or _has_invisible(cleaned)
        or not _has_visible_base(cleaned)
    ):
        return None
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        return None
    if _has_twin(cleaned):
        # Tag/rel twin spellings are one identity named twice, never
        # two distinct tags merged onto the master.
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
    # Exact plain str only: subclass strip()/len()/__iter__ lies used to
    # attest a padded, Cf-bearing or 100k uuid as a clean short one.
    if type(value) is not str or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if len(value) > max_chars:
        raise ValueError(f"{field} exceeds {max_chars} characters")
    if value != value.strip():
        # A padded twin (" u1 ") is the same entity named twice, not a
        # second duplicate of itself; refuse rather than canonicalise.
        raise ValueError(f"{field} must not carry surrounding whitespace")
    if "uuid" in field or field in ("to_uuid", "from_uuid", "merged_into"):
        if any(ch.isspace() for ch in value):
            raise ValueError(f"{field} must not contain whitespace")
    # Cs included: a lone-surrogate uuid cannot be encoded or matched
    # honestly, and a Cyrillic/Latin mix mints a look-alike namespace
    # that would group (and merge) apart from the real one.
    if _has_invisible(value):
        raise ValueError(f"{field} contains control or format characters")
    if not _has_visible_base(value):
        raise ValueError(f"{field} must contain a visible character")
    if unicodedata.normalize("NFKC", value) != value:
        # NFD/fullwidth/NBSP twins split one identity into two groups
        # (duplicates hidden) or mint a parallel namespace.
        raise ValueError(f"{field} must be NFKC-stable")
    if field != "normalized_name" and is_mixed_script_identifier(value):
        raise ValueError(f"{field} must not mix Cyrillic and Latin letters")
    if _has_twin(value) or (
            field != "normalized_name"
            and any(ch in "/\\[]" for ch in value)):
        # Separator/dot/colon/pipe/backslash/path/bracket/box twins
        # and non-ASCII digits render as the honest label while
        # grouping apart from it, hiding real duplicates or minting
        # a parallel namespace; refuse loudly instead of
        # canonicalising onto the honest key. ASCII / \ [ ] forge
        # paths/rendered headers in ids/namespaces (a normalized
        # name may honestly carry them). normalize_entity_name
        # output carrying a twin surfaces as a counted skip.
        raise ValueError(f"{field} must not contain separator look-alikes")
    return value


def _validated_entity(entity) -> Dict:
    if not _real_isinstance(entity, dict):
        raise ValueError("entity entries must be dicts")
    # Base-class reads: a dict subclass get() used to forge the whole
    # uuid/normalized_name/group_id identity over its stored values.
    get = lambda key: dict.get(entity, key)  # noqa: E731
    name = get("name")
    return {
        "uuid": _clean_label(get("uuid"), "entity uuid"),
        "name": name if type(name) is str else "",
        "normalized_name": _clean_label(
            get("normalized_name"), "normalized_name", MAX_NORMALIZED_CHARS
        ),
        "group_id": _clean_label(get("group_id"), "group_id"),
    }


async def fetch_entities(driver) -> List[Dict]:
    result = await _execute(
        driver,
        """
        MATCH (e:Entity)
        WHERE coalesce(e.deleted, false) = false
          AND e.group_id IS NOT NULL
        RETURN e.uuid AS uuid, coalesce(e.name, '') AS name, e.group_id AS group_id
        ORDER BY e.uuid
        """
    )
    records = _exact_items(getattr(result, "records", None))
    if records is None:
        raise ValueError("driver returned malformed records for entity fetch")
    if len(records) > MAX_ENTITIES:
        # Refuse rather than report a truncated namespace as complete.
        raise ValueError(f"entity fetch exceeds {MAX_ENTITIES} records")
    entities = []
    seen_uuids = set()
    skipped = 0
    for record in records:
        try:
            raw_name = _record_get(record, "name")
            raw_uuid = _record_get(record, "uuid")
            raw_group = _record_get(record, "group_id")
        except (KeyError, TypeError):
            skipped += 1
            continue
        name = raw_name if type(raw_name) is str else ""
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
        # Case twins inside one namespace are one entity named twice,
        # not a duplicate pair. The same uuid in a second namespace
        # is a different copy: hiding it behind a global seen-set
        # silently dropped a whole namespace's entity, so identity
        # here is (group_id, uuid); group_entities then surfaces the
        # cross-namespace uuid as an explicit identity conflict.
        identity = (_group_key(entity["group_id"]), _identity_key(entity["uuid"]))
        if identity in seen_uuids:
            skipped += 1
            continue
        seen_uuids.add(identity)
        entities.append(entity)
    if skipped:
        _safe_log("warning", 
            "fetch_entities skipped %d entities without a usable name/uuid/namespace",
            skipped,
        )
    return entities


async def fetch_entity_relationships(
    driver, entity_uuid: str, *, group_id=None
) -> Dict[str, List[dict]]:
    entity_uuid = _clean_label(entity_uuid, "entity uuid")
    group_id = _require_group_id(group_id)
    outgoing = await _execute(
        driver,
        """
        MATCH (e:Entity {uuid:$uuid, group_id:$group_id})-[r]->(target)
        RETURN type(r) AS rel_type, target.uuid AS target_uuid
        """,
        uuid=entity_uuid,
        group_id=group_id,
    )
    incoming = await _execute(
        driver,
        """
        MATCH (source)-[r]->(e:Entity {uuid:$uuid, group_id:$group_id})
        RETURN type(r) AS rel_type, source.uuid AS source_uuid
        """,
        uuid=entity_uuid,
        group_id=group_id,
    )
    def _rows(records, key):
        # Keep every row: the merge itself is Cypher-side, so dropping a
        # dirty row here would only make the transferred/dropped/unmoved
        # counts lie. A missing or blank other-end uuid stays None and is
        # counted as unmoved; a present uuid is kept exact for pair checks.
        records = _exact_items(records)
        if records is None:
            raise ValueError("driver returned malformed records for relationships")
        if len(records) > MAX_ENTITIES:
            raise ValueError(f"relationship fetch exceeds {MAX_ENTITIES} records")
        rows = []
        for record in records:
            try:
                rel_type, other = _record_get(record, "rel_type"), _record_get(record, key)
            except Exception:
                # Keep every row, malformed ones included: dropping a
                # row without keys made the transferred/unmoved counts
                # lie. It stays an unmoved None row.
                rows.append({"rel_type": None, key: None})
                continue
            clean_rel = _clean(rel_type, max_len=MAX_LABEL_CHARS)
            clean_other = _clean(other, max_len=MAX_LABEL_CHARS)
            if clean_other is not None and (
                any(ch.isspace() for ch in clean_other)
                or is_mixed_script_identifier(clean_other)
            ):
                clean_other = None
            rows.append({"rel_type": clean_rel, key: clean_other})
        return rows

    return {
        "outgoing": _rows(outgoing.records, "target_uuid"),
        "incoming": _rows(incoming.records, "source_uuid"),
    }


async def merge_entity_properties(
    driver, from_uuids: List[str], to_uuid: str, *, group_id=None
) -> Dict[str, int]:
    """Merge summary/tags into the master; report every loss.

    Invisible summaries, dirty tags and padded tags used to vanish
    silently (a padded tag was even stripped into a different,
    existing tag) while the duplicate was then soft-deleted. Losses
    are counted in the returned report and logged; a padded tag is
    dropped and counted, never silently rewritten.
    """
    to_uuid = _clean_label(to_uuid, "to_uuid")
    group_id = _require_group_id(group_id)
    from_items = _exact_items(from_uuids)
    if from_items is None:
        raise ValueError("from_uuids must be a list of entity uuids")
    if len(from_items) > MAX_ENTITIES:
        raise ValueError(f"from_uuids exceeds {MAX_ENTITIES} entries")
    uuids = []
    seen_identity = set()
    for entity_uuid in [*from_items, to_uuid]:
        cleaned = _clean_label(entity_uuid, "entity uuid")
        if _identity_key(cleaned) not in seen_identity:
            seen_identity.add(_identity_key(cleaned))
            uuids.append(cleaned)

    # One batched, namespace-scoped read for the whole group.
    result = await _execute(
        driver,
        """
        UNWIND $uuids AS entity_uuid
        MATCH (e:Entity {uuid: entity_uuid, group_id: $group_id})
        RETURN e.uuid AS uuid, e.summary AS summary, e.tags AS tags
        """,
        uuids=uuids,
        group_id=group_id,
    )
    records = _exact_items(getattr(result, "records", None))
    if records is None:
        raise ValueError("driver returned malformed records for property merge")
    if len(records) > MAX_ENTITIES:
        raise ValueError(f"property merge exceeds {MAX_ENTITIES} records")
    summaries = set()
    summary_chars = 0
    tags = set()
    scanned_tags = 0
    report = {"summaries_dropped": 0, "tags_dropped": 0,
              "tags_padded_dropped": 0}
    found: Dict[str, int] = {}
    for record in records:
        try:
            row_uuid = _record_get(record, "uuid")
            summary, raw_tags = _record_get(record, "summary"), _record_get(record, "tags")
        except (KeyError, TypeError) as exc:
            # A row without uuid/summary/tags keys cannot be attested
            # as a requested entity; it is an extra row, not a drop.
            raise RuntimeError(
                "driver returned a malformed entity row for property "
                f"merge in namespace {group_id!r}; refusing") from exc
        # Every returned row must be one that was asked for, exactly
        # once: summaries/tags were once merged from ALL rows, so a
        # third foreign row (another namespace's entity) poured its
        # summary/tags onto the master. Extra/unrequested/duplicate
        # row = refusal, before anything is accumulated or written.
        if type(row_uuid) is not str \
                or _identity_key(row_uuid) not in seen_identity \
                or _identity_key(row_uuid) in found:
            raise RuntimeError(
                f"driver returned an unrequested entity row "
                f"{row_uuid!r} for namespace {group_id!r}; "
                "refusing property merge")
        found[_identity_key(row_uuid)] = 1
        if type(summary) is str and summary.strip() and not _has_invisible(summary):
            if summary not in summaries:
                summary_chars += len(summary)
                if summary_chars > MAX_SUMMARY_CHARS:
                    raise ValueError(
                        "merged summary is too large; refusing to truncate"
                    )
                summaries.add(summary)
        elif summary is not None and not (type(summary) is str
                                          and not summary.strip()):
            # Invisible-bearing or non-string summary: dropped, counted.
            report["summaries_dropped"] += 1
        if raw_tags is None:
            continue
        tag_items = _exact_items(raw_tags)
        if tag_items is None:
            report["tags_dropped"] += 1
            continue
        scanned_tags += len(tag_items)
        if scanned_tags > MAX_TAGS * 10:
            raise ValueError(f"merged tags exceed {MAX_TAGS} entries; refusing to truncate")
        for tag in tag_items:
            if type(tag) is str and tag.strip() and tag != tag.strip():
                # Padded tag: stripping would silently turn it into a
                # different (possibly existing) tag. Drop and count.
                report["tags_padded_dropped"] += 1
                continue
            cleaned_tag = _clean(tag, max_len=MAX_LABEL_CHARS)
            if cleaned_tag is None:
                report["tags_dropped"] += 1
                continue
            tags.add(cleaned_tag)
            if len(tags) > MAX_TAGS:
                raise ValueError(
                    f"merged tags exceed {MAX_TAGS} entries; refusing to truncate"
                )

    # The master (and every duplicate) must exist exactly once in
    # this namespace; merging into a missing master attested success
    # while writing nowhere.
    for entity_uuid in uuids:
        count = found.get(_identity_key(entity_uuid), 0)
        if count != 1:
            raise RuntimeError(
                f"entity {entity_uuid!r} found {count} times in "
                f"namespace {group_id!r}; refusing property merge"
            )
    if any(report.values()):
        _safe_log("warning", "merge_entity_properties losses: %s", report)

    assignments = []
    params: Dict[str, object] = {"uuid": to_uuid, "group_id": group_id}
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
        write = await _execute(
            driver,
            f"MATCH (e:Entity {{uuid:$uuid, group_id:$group_id}}) "
            f"SET {', '.join(assignments)} RETURN count(e) AS updated",
            **params,
        )
        if _result_count(write, "updated") != 1:
            raise RuntimeError("property merge did not update exactly one master")
    return report


async def merge_entity_relationships(
    driver, from_uuid: str, to_uuid: str, *, group_id=None
) -> Dict[str, int]:
    """Move relationships using Neo4j 5.26+ dynamic relationship types.

    Edges between the duplicate and the master, and self-loops on the
    duplicate, become internal to the merged entity: they are deleted
    rather than moved, so no edge is left pointing at the deleted node.

    The master is MATCHed, never MERGEd: MERGE used to create an
    empty master node when it was absent and still attest success.
    Both endpoints must exist exactly once in the namespace, and
    every mutation result count is verified before returning.
    """
    from_uuid = _clean_label(from_uuid, "from_uuid")
    to_uuid = _clean_label(to_uuid, "to_uuid")
    group_id = _require_group_id(group_id)
    if _identity_key(from_uuid) == _identity_key(to_uuid):
        raise ValueError("cannot merge an entity into itself")
    precheck = await _execute(
        driver,
        """
        OPTIONAL MATCH (from:Entity {uuid:$from_uuid, group_id:$group_id})
        WITH count(from) AS from_count
        OPTIONAL MATCH (to:Entity {uuid:$to_uuid, group_id:$group_id})
        RETURN from_count, count(to) AS to_count
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
        group_id=group_id,
    )
    records = _exact_items(getattr(precheck, "records", None))
    if records is None or len(records) != 1:
        raise RuntimeError("driver returned no attested merge precheck")
    try:
        from_count = _record_get(records[0], "from_count")
        to_count = _record_get(records[0], "to_count")
    except (KeyError, TypeError) as exc:
        raise RuntimeError("driver returned no attested merge precheck") from exc
    # Exact int only: True/1.0/"1" once attested an endpoint count
    # the driver never returned as a count.
    if type(from_count) is not int or type(to_count) is not int \
            or from_count != 1 or to_count != 1:
        raise RuntimeError(
            f"merge endpoints must exist exactly once in namespace "
            f"{group_id!r} (from={from_count!r}, to={to_count!r})"
        )
    moved_out = _result_count(await _execute(
        driver,
        """
        MATCH (from:Entity {uuid:$from_uuid, group_id:$group_id})-[r]->(target),
              (to:Entity {uuid:$to_uuid, group_id:$group_id})
        WHERE target.uuid <> $to_uuid AND target.uuid <> $from_uuid
        MERGE (to)-[r2:$(type(r))]->(target)
        SET r2 += properties(r)
        WITH r DELETE r
        RETURN count(*) AS moved
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
        group_id=group_id,
    ), "moved")
    moved_in = _result_count(await _execute(
        driver,
        """
        MATCH (source)-[r]->(from:Entity {uuid:$from_uuid, group_id:$group_id}),
              (to:Entity {uuid:$to_uuid, group_id:$group_id})
        WHERE source.uuid <> $to_uuid AND source.uuid <> $from_uuid
        MERGE (source)-[r2:$(type(r))]->(to)
        SET r2 += properties(r)
        WITH r DELETE r
        RETURN count(*) AS moved
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
        group_id=group_id,
    ), "moved")
    deleted_pair = _result_count(await _execute(
        driver,
        """
        MATCH (from:Entity {uuid:$from_uuid, group_id:$group_id})-[r]-(to:Entity {uuid:$to_uuid, group_id:$group_id})
        WITH r DELETE r
        RETURN count(*) AS deleted
        """,
        from_uuid=from_uuid,
        to_uuid=to_uuid,
        group_id=group_id,
    ), "deleted")
    deleted_self = _result_count(await _execute(
        driver,
        """
        MATCH (from:Entity {uuid:$from_uuid, group_id:$group_id})-[r]->(from)
        WITH r DELETE r
        RETURN count(*) AS deleted
        """,
        from_uuid=from_uuid,
        group_id=group_id,
    ), "deleted")
    return {
        "moved_outgoing": moved_out,
        "moved_incoming": moved_in,
        "deleted_internal": deleted_pair + deleted_self,
    }


async def mark_entity_deleted(
    driver, uuid: str, merged_into: str, *, group_id=None
) -> None:
    uuid = _clean_label(uuid, "uuid")
    merged_into = _clean_label(merged_into, "merged_into")
    group_id = _require_group_id(group_id)
    if _identity_key(uuid) == _identity_key(merged_into):
        raise ValueError("an entity cannot be merged into itself")
    result = await _execute(
        driver,
        """
        MATCH (e:Entity {uuid:$uuid, group_id:$group_id})
        SET e.deleted=true, e.deleted_at=$deleted_at, e.merged_into=$merged_into
        RETURN count(e) AS updated
        """,
        uuid=uuid,
        group_id=group_id,
        deleted_at=datetime.now(timezone.utc).isoformat(),
        merged_into=merged_into,
    )
    if _result_count(result, "updated") != 1:
        raise RuntimeError("soft-delete did not update exactly one entity")


def group_entities(entities: List[Dict]) -> dict[tuple[str, str], List[Dict]]:
    """Group by (normalized_name, group_id), refusing ambiguous identity.

    Malformed entries raise instead of grouping under a blank/None key,
    a repeated uuid is counted once, and the same uuid claiming two
    different names/namespaces raises: that is an identity conflict a
    merge must never resolve silently.
    """
    items = _exact_items(entities)
    if items is None:
        raise ValueError("entities must be a list of entity dicts")
    if len(items) > MAX_ENTITIES:
        raise ValueError(f"entities exceeds {MAX_ENTITIES} entries")
    groups: dict[tuple[str, str], List[Dict]] = defaultdict(list)
    seen: Dict[str, tuple[str, str]] = {}
    # Grouping identity is the skeleton, not the exact spelling:
    # twin scopes ("log1"/"logl", "ace"/Cyrillic "асе"), twin names
    # and twin uuids ("ep1"/"epl") are one identity named twice --
    # exact keys hid real duplicates across twin scopes and
    # manufactured a duplicate pair out of one twin-spelled entity.
    # The returned key keeps the first exact (name, group_id)
    # spelling; rows keep their exact values, and mutation refuses
    # a group whose exact scope spellings differ (see
    # deduplicate_entities), so nothing merges across spellings.
    skeleton_to_key: Dict[tuple[str, str], tuple[str, str]] = {}
    for raw_entity in items:
        entity = _validated_entity(raw_entity)
        skeleton_key = (_identity_key(entity["normalized_name"]),
                        _group_key(entity["group_id"]))
        key = skeleton_to_key.setdefault(
            skeleton_key, (entity["normalized_name"], entity["group_id"]))
        # Case/homoglyph twins are one entity: counted once,
        # conflict still raises.
        previous_key = seen.get(_identity_key(entity["uuid"]))
        if previous_key is not None:
            if previous_key != skeleton_key:
                raise ValueError(
                    f"entity uuid {entity['uuid']!r} appears under two identities"
                )
            continue
        seen[_identity_key(entity["uuid"])] = skeleton_key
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
        "relationships_collapsed": 0,
        "relationships_dropped_internal": 0,
        "relationships_unmoved": 0,
        "summaries_dropped": 0,
        "tags_dropped": 0,
        "tags_padded_dropped": 0,
    }

    for (normalized_name, group_id), group in groups.items():
        if len(group) <= 1:
            continue
        if len({item["group_id"] for item in group}) > 1:
            # Twin scope spellings grouped for the report, but a
            # mutation is scoped by exact group_id: merging under
            # one spelling would miss (or misattest) the other
            # spelling's entities. Identity conflict, owner review.
            raise ValueError(
                f"duplicate group {normalized_name!r} spans twin "
                f"group_id spellings "
                f"{sorted({item['group_id'] for item in group})!r}; "
                "refusing to merge across spellings"
            )
        stats["duplicates_found"] += len(group) - 1
        master = min(group, key=lambda item: item["uuid"])
        duplicates = [item for item in group if item["uuid"] != master["uuid"]]
        _safe_log("info", 
            "Dedup group %r namespace=%s master=%s duplicates=%d",
            normalized_name,
            group_id,
            master["uuid"],
            len(duplicates),
        )
        report = await merge_entity_properties(
            driver,
            [item["uuid"] for item in duplicates],
            master["uuid"],
            group_id=group_id,
        )
        for key in ("summaries_dropped", "tags_dropped",
                    "tags_padded_dropped"):
            stats[key] += report[key]
        # The master's existing edges decide collapse: MERGE-ing a
        # duplicate edge onto an identical master edge (or a second
        # parallel duplicate edge) destroys one copy, so it is
        # counted as collapsed, never as transferred.
        master_rels = await fetch_entity_relationships(
            driver, master["uuid"], group_id=group_id)
        master_out = {(e["rel_type"], _identity_key(e["target_uuid"]))
                      for e in master_rels["outgoing"]
                      if _real_isinstance(e["target_uuid"], str)}
        master_in = {(e["rel_type"], _identity_key(e["source_uuid"]))
                     for e in master_rels["incoming"]
                     if _real_isinstance(e["source_uuid"], str)}
        for duplicate in duplicates:
            relationships = await fetch_entity_relationships(
                driver, duplicate["uuid"], group_id=group_id)
            pair = {_identity_key(duplicate["uuid"]), _identity_key(master["uuid"])}
            expected_moved = {"outgoing": 0, "incoming": 0}
            seen_out = set()
            for edge in relationships["outgoing"]:
                other = edge["target_uuid"]
                if _real_isinstance(other, str) and _identity_key(other) in pair:
                    stats["relationships_dropped_internal"] += 1
                elif _real_isinstance(other, str) and other.strip():
                    expected_moved["outgoing"] += 1
                    key = (edge["rel_type"], _identity_key(other))
                    if key in master_out or key in seen_out:
                        stats["relationships_collapsed"] += 1
                    else:
                        stats["relationships_transferred"] += 1
                        seen_out.add(key)
                else:
                    # Target has no uuid: the move query cannot match it
                    # (null comparison), so the edge stays unmoved.
                    stats["relationships_unmoved"] += 1
            seen_in = set()
            for edge in relationships["incoming"]:
                other = edge["source_uuid"]
                if _real_isinstance(other, str) and _identity_key(other) == _identity_key(duplicate["uuid"]):
                    continue  # self-loop already counted on the outgoing side
                if _real_isinstance(other, str) and _identity_key(other) in pair:
                    stats["relationships_dropped_internal"] += 1
                elif _real_isinstance(other, str) and other.strip():
                    expected_moved["incoming"] += 1
                    key = (edge["rel_type"], _identity_key(other))
                    if key in master_in or key in seen_in:
                        stats["relationships_collapsed"] += 1
                    else:
                        stats["relationships_transferred"] += 1
                        seen_in.add(key)
                else:
                    stats["relationships_unmoved"] += 1
            moved = await merge_entity_relationships(
                driver, duplicate["uuid"], master["uuid"], group_id=group_id)
            if (moved["moved_outgoing"] != expected_moved["outgoing"]
                    or moved["moved_incoming"] != expected_moved["incoming"]):
                raise RuntimeError(
                    "relationship move count does not match the fetched "
                    f"edges (expected {expected_moved}, driver {moved}); "
                    "refusing to attest the merge"
                )
            # Edges just moved now exist on the master for the next
            # duplicate's collapse accounting.
            master_out |= seen_out
            master_in |= seen_in
            await mark_entity_deleted(
                driver, duplicate["uuid"], master["uuid"], group_id=group_id)
            stats["entities_merged"] += 1
    return stats


async def main(dry_run: bool = True):
    if not _real_isinstance(dry_run, bool):
        raise TypeError("dry_run must be a bool")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    graphiti = await get_graphiti_client().ensure_ready()
    entities = await fetch_entities(graphiti.driver)
    groups = group_entities(entities)
    duplicates_total = sum(len(group) - 1 for group in groups.values() if len(group) > 1)

    _safe_log("info", "Entities: %d", len(entities))
    _safe_log("info", "Unique (normalized_name, group_id) groups: %d", len(groups))
    _safe_log("info", "Potential duplicates: %d", duplicates_total)

    if dry_run:
        _safe_log("info", "✅ Dry run complete; no mutations applied. Re-run with --apply to mutate.")
        return

    raise RuntimeError(APPLY_DISABLED_MESSAGE)


if __name__ == "__main__":
    try:
        import argparse

        parser = argparse.ArgumentParser(description="Namespace-safe Entity deduplication", allow_abbrev=False)
        parser.add_argument("--apply", action="store_true", help="Apply mutations; default is dry-run")
        args = parser.parse_args()
        asyncio.run(main(dry_run=not args.apply))
    except KeyboardInterrupt:
        # Genuine Ctrl-C and a forged interrupt with a secret-bearing
        # message both end here; the message is never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
