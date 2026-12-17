"""Backfill episodic embeddings for visible episodes only.

This mutator sends episode content to an external embedder, so every
record is re-validated in Python before anything leaves the process:
exact plain types (a str/list subclass must not show validation one
value and the embedder/driver another), a visible text base (invisible
-only content is not memory worth paying to embed), a clean one-line
uuid/group (no ANSI/newline log forging, no invisible-twin partition),
a capped deduplicated batch (driver LIMIT is a claim, not a bound),
a group-scoped conditional SET, and honest exact-int counts before
any "updated" / "100% coverage" attestation.
"""
import asyncio
import itertools
import logging
import math
import os
import sys
import unicodedata

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.driver_bounds import bounded_await
from core.graphiti_client import get_graphiti_client
from core.embeddings import get_embedding
from core.rate_limit_retry import with_rate_limit_retry
from core.erasure_guard import visible_node

EXPECTED_DIM = 1536
MAX_BATCHES = 10000  # hard stop: unbounded loop = unbounded embedder cost
BATCH_SIZE = 10
MAX_EMBED_CHARS = 12000
EMBED_TIMEOUT_S = 180.0  # retry sleep budget is 90s; a hung provider must not hang the run
DRIVER_TIMEOUT_S = 180.0  # fetch/update/final/ensure_ready were unbounded (2026-12-16 probe)

# Glyphs that render as blank space but are not whitespace: strip() keeps
# them, so invisible-only content attested as a real episode.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


from core.text_utils import MC_VIRAMA_GLYPHS, safe_type_name, safe_stderr_print

_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible(text: str) -> bool:
    return any(
        ch not in _BLANK_GLYPHS and ch not in _FORMAT_MN
        and unicodedata.category(ch)[0] in "LNSP"
        and unicodedata.category(ch) not in ("Co", "Cn")
        for ch in text
    )


def _clean_id(value: object, *, cap: int = 512) -> str | None:
    """Exact, one-line, visibly-spelled identifier or None.

    Refuses padding/internal whitespace, controls (ANSI/newline log
    forging), blank/private-use/unassigned glyphs, variation selectors
    and NFKC twin spellings (fullwidth/NFD/NBSP).
    """
    if type(value) is not str or not value or len(value) > cap:
        return None
    if value != value.strip() or any(ch.isspace() for ch in value):
        return None
    for ch in value:
        cat = unicodedata.category(ch)
        if ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS or ch in _FORMAT_MN or cat in ("Cc", "Cf", "Co", "Cn", "Cs", "Me", "Zl", "Zp"):
            return None
        if "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef":
            return None
    if unicodedata.normalize("NFKC", value) != value:
        return None
    # Letters/numbers/other-symbols only: bare "$"/"+" attested a
    # phantom uuid/group partition.
    if not any(unicodedata.category(ch)[0] in "LN"
               or unicodedata.category(ch) == "So" for ch in value):
        return None
    return value


def _real_isinstance(value, types) -> bool:
    # isinstance consults __class__: a hostile property raised
    # KeyboardInterrupt/SystemExit/custom BaseException verbatim (with
    # its message) out of the records classification, and a spoofed
    # __class__ attested a type the object is not (2026-12-17 probe).
    # Classify by the real type only; honest subclasses still count.
    return issubclass(type(value), types)


def _clean_group(value: object) -> tuple[bool, str | None]:
    """(ok, group): legacy null/empty group is its own partition, kept
    explicit; a dirty group is refused rather than merged into another."""
    # Exact empty str only: value == "" consulted a hostile __eq__
    # (BaseException with secret escaped, an always-True __eq__ attested
    # the legacy partition for a foreign group; 2026-12-17 probe).
    if value is None or (type(value) is str and value == ""):
        return True, None
    cleaned = _clean_id(value)
    return (cleaned is not None), cleaned


def _valid_vec(vec) -> bool:
    # Exact list: a subclass lying in __len__/__iter__ must not validate
    # one vector while the driver binds its (shorter/NaN) storage.
    return (type(vec) is list and len(vec) == EXPECTED_DIM
            and all(type(v) in (int, float) and math.isfinite(v) for v in vec))


def _record_get(record, key):
    """One field without trusting a subclass's get/__getitem__.

    Dict records are read through the base class (a dict subclass get()
    swapped uuid/text/group_id while storing other values, or raised a
    secret-bearing BaseException past except Exception); a real driver
    Record keeps its own get(), and every value is exact-type validated
    by the caller before it can attest anything. Fail closed to None.
    """
    if _real_isinstance(record, dict):
        return dict.get(record, key)
    try:
        getter = getattr(record, "get", None)
        if callable(getter):
            return getter(key)
        return record[key]
    except BaseException:  # noqa: BLE001 - sync driver read, fail closed
        return None


def _bounded_records(result, cap: int) -> list:
    """At most ``cap`` records, whatever the driver claims LIMIT did.

    Fail closed to [] (partial rows never attested as a batch): the
    records property, the isinstance classification and the record
    iterator are all driver-controlled sync surface, and a hostile
    __class__/property/iterator raised secret-bearing BaseException
    verbatim past except Exception (2026-12-17 probe, 16/28).
    """
    if type(cap) is not int or cap < 0:
        return []
    try:
        records = getattr(result, "records", None)
    except BaseException:  # noqa: BLE001 - driver-raised, fail closed
        return []
    if records is None or _real_isinstance(records, (str, bytes, dict)):
        return []
    if _real_isinstance(records, (list, tuple)):
        # Base-class slice, captured once: a subclass __iter__/__getitem__
        # must not show the cap one batch and the embedder another.
        base = list if _real_isinstance(records, list) else tuple
        return list(base.__getitem__(records, slice(cap)))
    try:
        return list(itertools.islice(iter(records), cap))
    except BaseException:  # noqa: BLE001 - driver-raised, fail closed
        return []


def _exact_count(value) -> int | None:
    if type(value) is not int or value < 0:
        return None
    return value


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("backfill")

async def backfill_embeddings():
    print("=== STARTING BACKFILL OF EPISODIC EMBEDDINGS ===")

    graphiti_client = get_graphiti_client()
    graphiti = await bounded_await(
        graphiti_client.ensure_ready(), DRIVER_TIMEOUT_S)
    driver = graphiti.driver

    batch_size = BATCH_SIZE
    total_updated = 0
    total_failed = 0

    for _batch_no in range(MAX_BATCHES):
        # Find episodes with NULL embedding
        # Erased/quarantined episodes must never reach the external embedder
        # nor regain searchability via a fresh embedding (2026-12-15).
        query = """
        MATCH (e:Episodic)
        WHERE e.embedding IS NULL AND coalesce(e.content, '') <> ''
          AND e.uuid IS NOT NULL AND trim(e.uuid) <> ''
          AND """ + visible_node("e") + """
        RETURN e.uuid AS uuid, e.content AS text, e.group_id AS group_id
        ORDER BY e.uuid
        LIMIT $batch
        """

        # bounded_await, not bare await/wait_for (2026-12-16 probe):
        # a cancel-swallowing driver hung the run unbounded and a
        # forged/late batch would be sent to the external embedder.
        result = await bounded_await(
            driver.execute_query(query, batch=batch_size), DRIVER_TIMEOUT_S)
        records = _bounded_records(result, batch_size)

        if not records:
            print("🎉 No more episodes with NULL embeddings found.")
            break

        print(f"Processing batch of {len(records)} episodes...")

        batch_updated = 0
        seen: set[tuple[str, str | None]] = set()
        for record in records:
            uuid = _clean_id(_record_get(record, 'uuid'))
            text = _record_get(record, 'text')
            group_ok, group_id = _clean_group(_record_get(record, 'group_id'))
            if uuid is None or not group_ok or type(text) is not str:
                total_failed += 1
                continue
            if (uuid, group_id) in seen:
                # Same episode twice in one batch: one embedder call, one SET.
                total_failed += 1
                continue
            seen.add((uuid, group_id))
            # Bound first, then judge visibility on exactly what is sent.
            embed_text = text[:MAX_EMBED_CHARS]
            if not _has_visible(embed_text):
                total_failed += 1
                continue

            try:
                if len(text) > MAX_EMBED_CHARS:
                    print(f"    ⚠️ Text too long ({len(text)} chars), truncating to {MAX_EMBED_CHARS} chars for embedding...")

                print(f"  Generating embedding for {uuid} (len={len(embed_text)})...")

                async def _gen():
                    return await get_embedding(embed_text)

                vec = await bounded_await(
                    with_rate_limit_retry(
                        _gen,
                        op_name=f"embed_{uuid[:8]}",
                        on_rate_limit=lambda s, a: print(f"    Rate limit hit, sleeping {s:.1f}s (attempt {a})")
                    ),
                    EMBED_TIMEOUT_S,
                )

                if not _valid_vec(vec):
                    print(f"    ❌ Failed: invalid embedding for {uuid}")
                    total_failed += 1
                    continue
                vec = list(vec)  # plain copy: validated == bound

                # Group-scoped conditional SET: a duplicate uuid in another
                # partition is not this episode and must not be mutated.
                update_query = """
                MATCH (e:Episodic {uuid: $uuid})
                WHERE e.embedding IS NULL AND """ + visible_node("e") + """
                  AND (($group_id IS NULL AND coalesce(e.group_id, '') = '')
                       OR e.group_id = $group_id)
                SET e.embedding = $vec
                RETURN count(e) AS updated
                """
                # Timed-out SET is "unknown, reconcile", never attested:
                # the except below counts it failed, not updated.
                upd = await bounded_await(
                    driver.execute_query(
                        update_query, uuid=uuid, vec=vec, group_id=group_id),
                    DRIVER_TIMEOUT_S)
                upd_records = _bounded_records(upd, 1)
                updated = _exact_count(
                    _record_get(upd_records[0], "updated")) if upd_records else None
                if updated != 1:
                    print(f"    ⚠️ Skipped {uuid}: erased/quarantined, already embedded, or unverified count")
                    total_failed += 1
                    continue
                print(f"    ✅ Updated {uuid}")
                total_updated += 1
                batch_updated += 1

            except Exception as e:
                print(f"    ❌ Error processing {uuid}: {safe_type_name(e)}")
                total_failed += 1

        # Prevent infinite loop if we can't update any in the batch
        if batch_updated == 0 and len(records) > 0:
             print("⚠️  WARNING: Could not update any episodes in this batch. Aborting to prevent infinite loop.")
             break

        # Small pause between batches to be nice to API
        await asyncio.sleep(0.5)

    print("\n=== BACKFILL COMPLETE ===")
    print(f"Total updated: {total_updated}")
    print(f"Total failed: {total_failed}")

    # Final Verification: exact counts or no coverage claim at all.
    final_query = """
    MATCH (e:Episodic)
    WHERE """ + visible_node("e") + """
    RETURN count(e) AS total,
           sum(CASE WHEN e.embedding IS NOT NULL THEN 1 ELSE 0 END) AS with_embedding
    """
    try:
        res = await bounded_await(
            driver.execute_query(final_query), DRIVER_TIMEOUT_S)
    except Exception:
        # A forged/late/hung final count must not attest coverage.
        print("WARNING: Final stats unverified; coverage not claimed.")
        return
    stats = _bounded_records(res, 1)
    total = _exact_count(_record_get(stats[0], "total")) if stats else None
    with_embedding = (_exact_count(_record_get(stats[0], "with_embedding"))
                      if stats else None)
    if total is None or with_embedding is None or with_embedding > total:
        print("WARNING: Final stats unverified; coverage not claimed.")
    elif total == 0:
        print("Final Stats: Total=0, With Embedding=0")
        print("No visible episodes; nothing to cover.")
    else:
        print(f"Final Stats: Total={total}, With Embedding={with_embedding}")
        if total == with_embedding:
            print("SUCCESS: 100% coverage!")
        else:
            print(f"WARNING: Still missing {total - with_embedding} embeddings.")

if __name__ == "__main__":
    try:
        asyncio.run(backfill_embeddings())
    except KeyboardInterrupt:
        # main.py mirror: genuine Ctrl-C and a forged interrupt with a
        # secret-bearing message both end here, message never printed.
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
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
