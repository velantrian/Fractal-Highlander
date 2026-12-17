#!/usr/bin/env python3
"""Namespace-safe Episodic deduplication utility.

Duplicates are equal only inside the same group_id and after text normalization.
Dry-run is the default. Mutation requires --apply; physical purge is a separate,
explicit option.
"""

import argparse
import asyncio
import sys
import unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from core.access_gate import _SKELETON, _SKELETON_UPPER, _identity_key
from core.driver_bounds import bounded_await
from core.graphiti_client import get_graphiti_client


# Single fingerprint authority: core.text_utils (ё/NFKC/format-char aware).
# A second local copy here silently diverged from ingest dedupe.
from core.text_utils import (  # noqa: E402,F401
    fingerprint,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    normalize_text as normalize,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MC_VIRAMA_GLYPHS,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    safe_type_name,
    safe_stderr_print,
)

_MAX_SCAN = 100_000
_MAX_ID_RAW = 4096
_MAX_TEXT_RAW = 1_000_000
_MAX_PURGE_DAYS = 365 * 100
_MAX_PURGED = 10**12
_DRIVER_TIMEOUT = 180
_INVISIBLE = {"Cc", "Cf", "Cn", "Co", "Cs", "Zl", "Zp"}
# Blank-rendering glyphs outside the invisible categories (braille
# blank is So, Hangul fillers Lo): a suffix of one mints a visually
# identical uuid/group twin, and "unknown"+blank smuggles the
# synthetic group past its exclusion.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler. Category Mn, so category-C
# refusal missed them; explicit here, not via mixed-script heuristic.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))

# Mc viramas / musical stems render as nothing on a Latin/digit base
# (same set as core.safe_graphiti / api.jobs): "ep1"+virama minted a
# twin uuid counted as a duplicate of itself, and "group"+virama hid
# real duplicates in a parallel namespace.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils

# Whole central twin registries (separator/dot/colon/pipe-backslash/
# path-bracket/box/Mc-virama/non-ASCII digit), as the closed modules
# apply them: "ep"+U+2010+"1" was a second episode beside "ep-1" (and
# a duplicate of itself), "personal"+U+00B7+"x" a parallel namespace
# hiding real duplicates, "///"/"[personal]"/internal space passed.
# Honest ASCII delimiters (- _ . : | ') stay legal; ASCII / \ [ ]
# forge paths/rendered headers and are refused with their twins.
_ID_TWINS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES
    | IDENTIFIER_COLON_LOOKALIKES
    | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES
    | MODEL_SEPARATOR_BOX_LOOKALIKES
    | _MC_VIRAMAS
    | frozenset("/\\[]")
)


def _has_visible_base(text: str) -> bool:
    """A letter/digit/So symbol a reader can actually see. Bare "$"
    (Sc) or "..." is a phantom, braille-blank/Hangul-filler render
    blank despite So/Lo, Mc viramas render as nothing."""
    return any(
        ch not in _BLANK_GLYPHS
        and ch not in _MC_VIRAMAS
        and (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
        for ch in text
    )
# Visual-twin identity is the central skeleton (core.access_gate):
# cross-script homoglyphs, rare glyphs, and same-script l/I/1 +
# O/0. The local fold here missed same-script/rare twins, so
# "ep1"/"epl" manufactured a self-duplicate and twin groups
# ("log1"/"logl", "ace"/"асе") hid real duplicates in a parallel
# scope while dedupe_review already grouped them as one
# (2026-12-16 probe). Stored ids stay verbatim; only grouping/
# self checks fold. Case still separates group namespaces (pinned
# judgement: "Personal" != "personal"), so the group key folds
# only indistinguishable glyphs, never case.


def _real_isinstance(value, types) -> bool:
    """isinstance by real type only, never consulting ``__class__``.

    A hostile ``__class__`` property raises (KeyboardInterrupt /
    SystemExit carrying a secret) out of plain isinstance, and a
    spoofed ``__class__ = str/list/dict/datetime`` passes it only to
    crash the unbound base-class read with a raw TypeError. Honest
    subclasses still classify by their real type and are read
    through the base class (2026-12-17 probe: 8/11 holes).
    """
    return issubclass(type(value), types)


def _plain(value, max_raw: int) -> str | None:
    """Plain-str rebuild without subclass hooks (lying strip/casefold/len)."""
    if not _real_isinstance(value, str) or str.__len__(value) > max_raw:
        return None
    return str.__getitem__(value, slice(None))


def _clean_id(value) -> str | None:
    """Canonical id, same policy as core.memory_ops._clean_id: NFKC +
    strip, invisible/mixed-script refused. Fullwidth/invisible twins of
    a group therefore land on (or fall out of) the real namespace
    instead of minting a parallel one that hides duplicates, and the
    synthetic 'unknown' group cannot be smuggled past its exclusion."""
    plain = _plain(value, _MAX_ID_RAW)
    if plain is None:
        return None
    cleaned = unicodedata.normalize("NFKC", plain).strip()
    if (
        not cleaned
        or len(cleaned) > 512
        or any(unicodedata.category(ch) in _INVISIBLE or ch in _BLANK_GLYPHS
               or ch in _FORMAT_MN
               or ch in _MC_VIRAMAS
               for ch in cleaned)
        or not _has_visible_base(cleaned)
        or any("\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"
               for ch in cleaned)
        or any(ch.isspace() or ch in _ID_TWINS for ch in cleaned)
        or cleaned[0] in IDENTIFIER_DOT_LOOKALIKES
        or cleaned[-1] in IDENTIFIER_DOT_LOOKALIKES
        or has_identifier_dot_lookalike(cleaned)
        or has_non_ascii_decimal_digit(cleaned)
        or is_mixed_script_identifier(cleaned)
    ):
        return None
    return cleaned


def _uid_key(cleaned_uid: str) -> str:
    # Case/homoglyph/same-script twins are one episode, not a
    # duplicate of itself.
    return _identity_key(cleaned_uid)


_UNKNOWN_KEY = _identity_key("unknown")

# Same-script twins, case-preserving: l/I/i read as 1, O/o as 0.
_GROUP_SAME_SCRIPT = str.maketrans({"l": "1", "I": "1", "i": "1",
                                   "O": "0", "o": "0"})


def _group_key(cleaned_group: str) -> str:
    """Scope key: homoglyph/same-script twins are one scope, case
    still separates namespaces (see header note)."""
    return cleaned_group.translate(_SKELETON_UPPER) \
        .translate(_SKELETON).translate(_GROUP_SAME_SCRIPT)


def _bounded_rows(value, cap: int = _MAX_SCAN) -> list:
    """At most `cap` rows; list/tuple snapshotted via the base class
    so a subclass iterator cannot invent rows, other iterables walked
    with a hard cap and per-step failure isolation."""
    if value is None or _real_isinstance(value, (str, bytes, dict)):
        return []
    if type(value) is list:
        return list.__getitem__(value, slice(0, cap))
    if type(value) is tuple:
        return list(tuple.__getitem__(value, slice(0, cap)))
    # Subclass containers: snapshot stored items via the base class,
    # never the subclass iterator story.
    if _real_isinstance(value, list):
        return list.__getitem__(value, slice(0, cap))
    if _real_isinstance(value, tuple):
        return list(tuple.__getitem__(value, slice(0, cap)))
    rows = []
    try:
        iterator = iter(value)
    except Exception:
        return []
    for _ in range(cap):
        try:
            rows.append(next(iterator))
        except StopIteration:
            break
        except Exception:
            break
    return rows


class FetchStats(tuple):
    """(episodes, malformed) plus an explicit truncation flag.

    Unpacks as the historical 2-tuple; ``.truncated`` attests whether
    the scan cap cut rows off (100005 rows once scanned as a silent
    100000, attesting a complete scan that never happened).
    """

    def __new__(cls, episodes, malformed, truncated):
        self = super().__new__(cls, (episodes, malformed))
        self.episodes = episodes
        self.malformed = malformed
        self.truncated = truncated
        return self


async def fetch_episodes_with_stats(driver) -> FetchStats:
    """Episodes plus the count of malformed rows skipped.

    A malformed record used to vanish silently while the report's
    "Episodes scanned" counted only the survivors, attesting a
    complete scan that never happened. Truncation at the scan cap
    is flagged on the result, never silent.
    """
    # bounded_await, not wait_for (2026-12-16 probe): a driver
    # swallowing CancelledError attested forged episodes / write
    # counts (updated=1, purged=999) at the budget and late ones
    # at 7x it; driver TimeoutError masqueraded as budget expiry
    # and a self-cancel escaped as outer cancellation. Abandoned
    # reply is discarded, never attested; only real expiry is
    # TimeoutError, driver TimeoutError/self-cancel are clean
    # RuntimeError, outer cancel propagates. A mutation timeout
    # means "unknown, reconcile", not "did not happen".
    result = await bounded_await(
        driver.execute_query(
            """
            MATCH (e:Episodic)
            WHERE coalesce(e.deleted, false) = false
            RETURN e.uuid AS uuid,
                   coalesce(e.content, e.episode_body, '') AS text,
                   coalesce(e.group_id, 'unknown') AS group_id,
                   e.created_at AS created_at,
                   e.reference_time AS reference_time
            """
        ),
        _DRIVER_TIMEOUT,
    )
    episodes = []
    malformed = 0
    # One row past the cap proves truncation; exactly _MAX_SCAN is complete.
    raw_rows = _bounded_rows(getattr(result, "records", None), _MAX_SCAN + 1)
    truncated = len(raw_rows) > _MAX_SCAN
    for record in raw_rows[:_MAX_SCAN]:
        try:
            if _real_isinstance(record, dict):
                get = lambda k: dict.get(record, k)  # noqa: E731 - no subclass hooks
            else:
                get = lambda k: record[k]  # noqa: E731
            episodes.append({
                "uuid": get("uuid"),
                "text": get("text") or "",
                "group_id": get("group_id"),
                "created_at": get("created_at"),
                "reference_time": get("reference_time"),
            })
        except Exception:
            malformed += 1  # counted, not silently dropped
            continue
    return FetchStats(episodes, malformed, truncated)


async def fetch_episodes(driver) -> list[dict]:
    episodes, _malformed = await fetch_episodes_with_stats(driver)
    return episodes


def duplicate_groups(episodes) -> list[list[dict]]:
    """Namespace-scoped duplicate groups from raw episode rows.

    Empty bodies, missing uuids and the synthetic 'unknown' group are
    not duplicates of each other; the same uuid listed twice is one
    episode. Pure and read-only so it can be tested without Neo4j.
    Identity is canonicalised before grouping: a case/invisible/
    homoglyph twin of a uuid is the same episode (never a duplicate
    candidate against itself), and a twin group_id (homoglyph or
    same-script l/1, O/0; case still separates) is one scope, so
    it cannot hide real duplicates in a parallel namespace. Rows
    keep their exact
    group_id: a mutation addressed by one spelling still matches
    only that spelling and fails its attested count otherwise.
    """
    groups: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    for episode in _bounded_rows(episodes):
        if not _real_isinstance(episode, dict):
            continue
        # Base-class reads: a dict subclass get() forged uuid/group/text
        # while the stored row kept other values.
        uid = _clean_id(dict.get(episode, "uuid"))
        group = _clean_id(dict.get(episode, "group_id"))
        text = _plain(dict.get(episode, "text"), _MAX_TEXT_RAW)
        # Invisible/punctuation-only bodies normalize to the empty
        # fingerprint: grouping them attested duplicates of nothing,
        # against the empty-body exclusion above.
        if uid is None or group is None or text is None \
                or not _has_visible_base(text):
            continue
        if _identity_key(group) == _UNKNOWN_KEY:
            continue
        row = {
            "uuid": uid,
            "group_id": group,
            "text": text,
            "created_at": dict.get(episode, "created_at"),
            "reference_time": dict.get(episode, "reference_time"),
            "fp": fingerprint(text),
        }
        groups[(_group_key(group), row["fp"])].setdefault(
            _uid_key(uid), row)
    return [list(by_uuid.values()) for by_uuid in groups.values()
            if len(by_uuid) > 1]


def _require_group_id(group_id) -> str:
    """Every mutation is namespace-scoped: a bare uuid matches the
    same-uuid copy in every group, so an unscoped helper would
    soft-delete/merge across namespaces. No group, no mutation."""
    clean = _clean_id(group_id)
    if clean is None or _identity_key(clean) == _UNKNOWN_KEY:
        raise ValueError("a clean group_id is required for mutation")
    return clean


def _result_count(result, field: str = "updated") -> int:
    """One attested count from a mutation result, or raise.

    Same contract as dedupe_entities._result_count: a mutation that
    never reads the driver result attests success for a write that
    may have matched nothing (records=[] once passed silently) or
    several same-uuid copies.
    """
    records = getattr(result, "records", None)
    if _real_isinstance(records, list):
        rows = list.__getitem__(records, slice(None))
    elif _real_isinstance(records, tuple):
        rows = list(tuple.__getitem__(records, slice(None)))
    else:
        raise RuntimeError(f"driver returned no attested {field} count")
    if len(rows) != 1:
        raise RuntimeError(f"driver returned no attested {field} count")
    record = rows[0]
    try:
        value = dict.get(record, field) if _real_isinstance(record, dict) \
            else record[field]
    except Exception as exc:
        raise RuntimeError(
            f"driver returned no attested {field} count") from exc
    if type(value) is not int or not 0 <= value <= _MAX_SCAN:
        raise RuntimeError(f"driver returned an inconsistent {field} count")
    return value


async def set_fingerprint(driver, uuid: str, fp: str, *, group_id=None) -> None:
    clean_uuid = _clean_id(uuid)
    plain_fp = _plain(fp, 64)
    if clean_uuid is None or plain_fp is None or len(plain_fp) != 64 or \
            any(ch not in "0123456789abcdef" for ch in plain_fp):
        raise ValueError("uuid and a sha256 hex fingerprint are required")
    clean_group = _require_group_id(group_id)
    result = await bounded_await(
        driver.execute_query(
            "MATCH (e:Episodic {uuid:$uuid, group_id:$group_id}) "
            "SET e.fingerprint=$fp RETURN count(e) AS updated",
            uuid=clean_uuid,
            group_id=clean_group,
            fp=plain_fp,
        ),
        _DRIVER_TIMEOUT,
    )
    if _result_count(result) != 1:
        raise RuntimeError(
            "fingerprint write did not update exactly one episode")


async def mark_duplicate(driver, uuid: str, master_uuid: str, *,
                         group_id=None) -> None:
    clean_uuid = _clean_id(uuid)
    clean_master = _clean_id(master_uuid)
    if clean_uuid is None or clean_master is None:
        raise ValueError("uuid and master_uuid must be clean ids")
    if _uid_key(clean_uuid) == _uid_key(clean_master):
        raise ValueError("an episode cannot be a duplicate of itself")
    clean_group = _require_group_id(group_id)
    result = await bounded_await(
        driver.execute_query(
            """
            MATCH (e:Episodic {uuid:$uuid, group_id:$group_id})
            MATCH (m:Episodic {uuid:$master, group_id:$group_id})
            SET e.deleted=true, e.duplicate_of=$master, e.deleted_at=$deleted_at
            RETURN count(e) AS updated
            """,
            uuid=clean_uuid,
            master=clean_master,
            group_id=clean_group,
            deleted_at=datetime.now(timezone.utc).isoformat(),
        ),
        _DRIVER_TIMEOUT,
    )
    if _result_count(result) != 1:
        raise RuntimeError(
            "duplicate mark did not update exactly one episode")


async def purge_deleted(driver, days: int, *, group_id=None) -> int:
    if type(days) is not int or not 1 <= days <= _MAX_PURGE_DAYS:
        raise ValueError(f"days must be an integer within [1, {_MAX_PURGE_DAYS}]")
    clean_group = _require_group_id(group_id)
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    result = await bounded_await(
        driver.execute_query(
            """
            MATCH (e:Episodic)
            WHERE e.group_id = $group_id
              AND e.deleted = true
              AND e.deleted_at IS NOT NULL
              AND datetime(e.deleted_at) < datetime($cutoff)
            DETACH DELETE e
            RETURN count(*) AS purged
            """,
            cutoff=cutoff.isoformat(),
            group_id=clean_group,
        ),
        _DRIVER_TIMEOUT,
    )
    records = _bounded_rows(getattr(result, "records", None))
    if not records:
        return 0
    record = records[0]
    purged = dict.get(record, "purged") if _real_isinstance(record, dict) else None
    if purged is None and not _real_isinstance(record, dict):
        try:
            purged = record["purged"]
        except Exception:
            purged = None
    # A bool/negative/absurd count is an inconsistent driver answer,
    # never an attested purge total.
    if type(purged) is not int or not 0 <= purged <= _MAX_PURGED:
        raise RuntimeError("driver returned an inconsistent purged count")
    return purged


def _plain_datetime(value) -> datetime | None:
    """Exact datetime rebuilt from base-class fields, else None.

    A datetime subclass with a lying isoformat() ("0000-00-00") once
    chose itself master; an arbitrary object with isoformat() was
    called at all (and a raising one crashed the sort).
    """
    if not _real_isinstance(value, datetime):
        return None
    return datetime(
        datetime.year.__get__(value), datetime.month.__get__(value),
        datetime.day.__get__(value), datetime.hour.__get__(value),
        datetime.minute.__get__(value), datetime.second.__get__(value),
        datetime.microsecond.__get__(value),
        tzinfo=datetime.tzinfo.__get__(value),
        fold=datetime.fold.__get__(value))


def _master_sort_key(item: dict):
    # Timestamp only as exact str (plain-rebuilt, must parse as ISO)
    # or datetime (rebuilt via base class). Anything else is unknown
    # and sorts last: an unknown/hostile timestamp must never win
    # master selection by forgery or by sorting as "".
    unknown = "\uffff"
    parsed = None
    for field in ("reference_time", "created_at"):
        timestamp = dict.get(item, field)
        if timestamp is None:
            continue
        plain_dt = _plain_datetime(timestamp)
        if plain_dt is not None:
            parsed = plain_dt
            break
        plain_ts = _plain(timestamp, 128) if type(timestamp) is str else None
        if plain_ts:
            # Central contract, not bare fromisoformat: a twin spelling
            # ("+00:60" carried an hour, arbitrary separator, week
            # without weekday, "-00:00") sorted as a stated moment and
            # could win master selection while normalize_dt refused
            # the same string (2026-12-17 probe). Naive still UTC.
            from core.datetime_utils import normalize_dt

            parsed = normalize_dt(plain_ts)
            if parsed is not None:
                break
    if parsed is None:
        return (unknown, _clean_id(dict.get(item, "uuid")) or "")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (parsed.astimezone(timezone.utc).isoformat(),
            _clean_id(dict.get(item, "uuid")) or "")


async def main(*, dry_run: bool = True, purge_days: int | None = None):
    graphiti = await get_graphiti_client().ensure_ready()
    driver = graphiti.driver
    stats = await fetch_episodes_with_stats(driver)
    episodes, malformed = stats

    dup_groups = duplicate_groups(episodes)
    duplicates = sum(len(items) - 1 for items in dup_groups)
    print(f"Episodes scanned: {len(episodes) + malformed} "
          f"(usable {len(episodes)}, malformed skipped {malformed})")
    if stats.truncated:
        print(f"⚠️ Scan truncated at {_MAX_SCAN} rows: "
              "results cover a prefix, not the whole graph")
    print(f"Namespace-scoped duplicate candidates: {duplicates}")

    if dry_run:
        print("✅ Dry run complete; no mutations applied. Re-run with --apply to mutate.")
        return

    # Deduplication with mutations is disabled until provenance-preserving
    # canonical identity and Graphiti-backed regression tests are available.
    raise RuntimeError("episode deduplication apply is disabled pending safety review")

    fingerprints_set = 0
    duplicates_marked = 0
    for items in dup_groups:
        for episode in items:
            await set_fingerprint(driver, episode["uuid"], episode["fp"],
                                  group_id=episode["group_id"])
            fingerprints_set += 1

        if len(items) <= 1:
            continue
        ordered = sorted(items, key=_master_sort_key)
        master_uuid = ordered[0]["uuid"]
        for duplicate in ordered[1:]:
            await mark_duplicate(driver, duplicate["uuid"], master_uuid,
                                 group_id=duplicate["group_id"])
            duplicates_marked += 1

    print(f"Fingerprints set: {fingerprints_set}")
    print(f"Duplicates soft-deleted: {duplicates_marked}")

    if purge_days is not None:
        if type(purge_days) is not int or not 1 <= purge_days <= _MAX_PURGE_DAYS:
            raise ValueError(f"purge_days must be within [1, {_MAX_PURGE_DAYS}]")
        purged = 0
        for group_id in sorted({item["group_id"] for items in dup_groups
                                for item in items}):
            purged += await purge_deleted(driver, purge_days,
                                          group_id=group_id)
        print(f"Physically purged deleted episodes older than {purge_days} days: {purged}")


if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description="Namespace-safe Episodic deduplication", allow_abbrev=False)
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Apply soft-delete/fingerprint mutations. Default is dry-run.",
        )
        parser.add_argument(
            "--purge-deleted-days",
            type=int,
            default=None,
            help="With --apply, hard-delete already soft-deleted episodes older than N days",
        )
        args = parser.parse_args()
        # Validate before connecting: a purge request without --apply must
        # never be silently ignored, and apply is disabled pending safety
        # review -- fail fast instead of scanning the whole graph first.
        if args.purge_deleted_days is not None and not args.apply:
            parser.error("--purge-deleted-days requires --apply")
        if args.purge_deleted_days is not None and args.purge_deleted_days < 1:
            parser.error("--purge-deleted-days must be >= 1")
        if args.apply:
            parser.error("episode deduplication apply is disabled pending safety review")
        asyncio.run(main(dry_run=True, purge_days=None))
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
