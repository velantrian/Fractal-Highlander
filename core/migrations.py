from __future__ import annotations

import asyncio
import re
import stat as stat_module
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Iterable
from uuid import uuid4

from core.driver_bounds import bounded_await
from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier, safe_type_name,
    redact_credential_text,
)


MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


MAX_MIGRATION_BYTES = 1_000_000
MAX_MIGRATIONS = 1000
MAX_STATEMENTS = 1000
_DRIVER_TIMEOUT = 180.0


# Blank glyphs render as nothing yet are ordinary Lo/So/Mn characters:
# "001.cypher" + U+2800 ledger-matched as a different migration from
# "001.cypher", so its statements re-ran in a parallel namespace, and an
# invisible-only id/checksum attested as a real one. Private-use (Co)
# and noncharacters (Cn) are the same invisible-twin shape.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank (Lo) and musical null notehead (So)
    # render as nothing too: "001" + U+13441 + ".cypher" ledger-matched
    # as a different migration and re-ran its statements, a blank-only
    # id/checksum/statement attested as a real one. Visible Egyptian
    # lost sign U+13443 and real notehead U+1D158 stay legitimate.
    "\U00013441\U00013442\U0001d159"
)

# Invisible Mn modifiers (centre core.text_utils _FORMAT_RE): Mongolian
# free variation selectors, Egyptian mirror/damaged modifiers and the
# Khitan filler render as nothing yet are not Cf/Me, so they twinned
# the checksum and the ledger status ("applied" + filler) while the
# id check only caught them incidentally via mixed-script.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456))
)

# Spacing combining viramas / musical stems (Mc) render as nothing yet
# are not Mn/Me: "001.cypher" + virama ledger-matched as a different
# migration and re-ran its statements; the same glyph twinned the
# checksum and the ledger status. Same set as config/identity/verifier;
# a visible Mc such as U+093E stays legal.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _real_isinstance(value, types) -> bool:
    # isinstance() consults a hostile __class__ property: raising
    # KeyboardInterrupt/SystemExit/custom BaseException(secret) escaped
    # verbatim at every site below (2026-12-17 probe, 24/29). Classify
    # by the real type instead; honest subclasses still pass and are
    # read through the base class by callers, forged __class__ spoofs
    # attest nothing. Same mirror as core/context_guard.
    return issubclass(type(value), types)


def _has_invisible(text: str) -> bool:
    return any(
        unicodedata.category(c) in {"Cc", "Cf", "Cn", "Co", "Cs", "Zl", "Zp", "Me"}
        or c in _BLANK_GLYPHS
        or c in _MC_VIRAMAS
        or c in _FORMAT_MN
        or 0xFE00 <= ord(c) <= 0xFE0F
        or 0xE0100 <= ord(c) <= 0xE01EF
        for c in text
    )


def _has_visible_base(text: str) -> bool:
    # A combining-mark-only or blank-only value has no visible identity
    # to attest; honest ids/checksums carry a letter, number or other
    # symbol (So). A bare currency sign ("$", Sc) attested a phantom.
    return any(
        (unicodedata.category(c)[0] in "LN"
         or unicodedata.category(c) == "So")
        and c not in _BLANK_GLYPHS
        and c not in _MC_VIRAMAS
        and c not in _FORMAT_MN
        for c in text
    )


def _is_canonical_migration_id(mid) -> bool:
    # Bidi/zero-width/homoglyph ids render as an existing migration yet
    # ledger-match as a different one, so its statements would re-run.
    # Exact plain str only: a subclass lying in strip()/__eq__/__hash__
    # attested one id while storing another. NFKC-unstable ids (NFD
    # twins of an NFC file) are refused, never canonicalised onto the
    # stored key of a different migration.
    return (
        type(mid) is str
        and 0 < len(mid) <= 255
        and mid == mid.strip()
        and mid == unicodedata.normalize("NFKC", mid)
        and "/" not in mid
        and "\\" not in mid
        # Path/bracket look-alikes (fraction slash, lenticular
        # brackets) render as a path/"[001]" header yet ledger-match
        # as a different migration and re-run its statements; same
        # central registry as identity/config/authorship.
        and not any(c in IDENTIFIER_PATH_BRACKET_LOOKALIKES or c in "[]"
            # Box/colon separator twins (central registries): render as
            # "velan|x"/"velan:x" yet keyed a parallel id beside it.
            or c in MODEL_SEPARATOR_BOX_LOOKALIKES
            or c in IDENTIFIER_COLON_LOOKALIKES
            # Dash/underscore/apostrophe twins ("001\u2010x.cypher")
            # render as the honest "001-x.cypher" yet ledger-match as
            # a different migration and re-run its statements
            # (2026-12-16 probe); honest ASCII -/_/. stay legal.
            or c in IDENTIFIER_SEPARATOR_LOOKALIKES
                    for c in mid)
        and not has_identifier_dot_lookalike(mid)
        and not any(ch.isspace() for ch in mid)
        and not _has_invisible(mid)
        and _has_visible_base(mid)
        and not is_mixed_script_identifier(mid)
    )


# Skeleton twins (2026-12-16 probe): "l1.cypher"/"I1.cypher",
# "ace"/all-Cyrillic "асе", "log1"/"logl" passed every casefold-only
# duplicate check as two migrations / two ledger rows, so a renamed
# twin file re-ran statements the ledger already attested. Same
# registries as Observer/access_gate/config/gateway: cross-script
# homoglyphs (upper folded before casefold so В/B, Н/H, Η/H survive)
# + same-script l/I/1, O/0; S/5, Z/2, B/8, rn/m, cl/d stay distinct.
# Stored ids verbatim; a singleton twin-shaped id stays valid.
_IDENTITY_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_IDENTITY_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_IDENTITY_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_IDENTITY_SKELETON_UPPER)) \
        .translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _echo(value) -> str:
    """Bounded, single-line echo for error messages.

    A malformed id/ledger cell was echoed verbatim: a 100k-char id or a
    ledger row carrying a newline + secret landed whole in the error
    (and every log that records it). Cap, flatten, redact credentials.
    """
    if type(value) is not str:
        return f"<{safe_type_name(value)}>"
    text = value[:512]
    # Central redactor: the local two-regex copy leaked quoted/
    # multi-word passphrases, prefixed keys, auth headers and
    # homoglyph/fullwidth spellings (probed 2026-12-17).
    text = redact_credential_text(text)
    text = "".join(ch if ch.isprintable() and not _has_invisible(ch) else "?"
                   for ch in text)
    return text[:80] + ("..." if len(value) > 80 else "")


def _plain_or_none(value, *, max_len: int) -> bool:
    # Empty stays allowed (legacy rows fail closed downstream as a
    # checksum mismatch / partial state); an invisible-only value is
    # malformed, never a status/checksum/token anyone can read back.
    return value is None or (
        type(value) is str
        and len(value) <= max_len
        and not _has_invisible(value)
        and (value == "" or _has_visible_base(value))
    )


@dataclass(frozen=True)
class Migration:
    migration_id: str
    checksum: str
    statements: tuple[str, ...]

    def __post_init__(self) -> None:
        mid = self.migration_id
        if not _is_canonical_migration_id(mid):
            raise ValueError(f"invalid migration_id: {_echo(mid)}")
        if (
            type(self.checksum) is not str
            or not 0 < len(self.checksum) <= 128
            or self.checksum != self.checksum.strip()
            or _has_invisible(self.checksum)
            or not _has_visible_base(self.checksum)
        ):
            raise ValueError(f"invalid migration checksum for {mid}")
        # Exact containers/elements only: a list subclass inventing its
        # iteration, or a str subclass whose strip() returns different
        # Cypher than it stores, executed statements the checksum never
        # attested.
        if type(self.statements) not in (list, tuple):
            raise TypeError(f"migration {mid} statements must be a list of strings")
        snapshot = list(self.statements)
        if not snapshot:
            # An empty migration attests "applied" for content that
            # does not exist; a comment-only file is a mistake to
            # surface loudly, not a phantom ledger row.
            raise ValueError(f"migration {mid} has no statements")
        if len(snapshot) > MAX_STATEMENTS:
            raise ValueError(f"migration {mid} has too many statements")
        cleaned = []
        total = 0
        for stmt in snapshot:
            if type(stmt) is not str or len(stmt) > MAX_MIGRATION_BYTES:
                raise ValueError(f"migration {mid} has an empty/non-string statement")
            total += len(stmt)
            if total > MAX_MIGRATION_BYTES:
                raise ValueError(f"migration {mid} statements exceed size cap")
            stripped = stmt.strip()
            if not stripped or not _has_visible_base(stripped):
                # A punctuation/currency-only "statement" ("...", "$")
                # passed validation, took the 'applying' claim, then
                # failed at the driver and poisoned the ledger into
                # partial-unknown; refuse it before any claim.
                raise ValueError(f"migration {mid} has an empty/non-string statement")
            cleaned.append(stripped)
        # Tuple, not list: a frozen dataclass holding a shared list let
        # callers append empty/non-string/unbounded statements after
        # validation, and apply_migrations would execute them verbatim.
        object.__setattr__(self, "statements", tuple(cleaned))

    @property
    def content_checksum(self) -> str:
        """Digest bound to the statements themselves.

        ``checksum`` alone is an opaque ledger token (file hash from
        load_migrations, legacy short tokens in tests/callers): a
        caller could keep the token and swap the statements, and the
        ledger comparison would attest the new content as the old.
        apply_migrations records/compares this digest alongside it,
        so content drift under a kept token fails closed.
        """
        return sha256("\n".join(self.statements).encode("utf-8")).hexdigest()


def _split_cypher(text: str) -> list[str]:
    """Split Cypher on top-level ';' only.

    Semicolons and comment markers inside '...', "..." or `...` literals are
    data, not syntax: the old line-based splitter merged two statements on
    one line into one query and silently deleted '//' lines inside string
    literals, so the checksum attested text the graph never received.
    Comments outside literals are dropped. Unterminated literal/comment is
    an error, never a silently truncated migration.
    """
    if not _real_isinstance(text, str):
        raise TypeError("migration text must be a string")
    # Rebuild from stored characters: a str subclass overriding
    # __getitem__/__len__ fed the splitter forged Cypher.
    text = str.__getitem__(text, slice(None))
    if len(text) > MAX_MIGRATION_BYTES:
        raise ValueError("migration text exceeds size cap")
    parts: list[str] = []
    buf: list[str] = []
    i, n = 0, len(text)
    quote: str | None = None
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and quote != "`" and nxt:
                buf.append(nxt)
                i += 2
                continue
            if ch == quote:
                if quote == "`" and nxt == "`":  # escaped backtick in identifier
                    buf.append(nxt)
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            end_comment = text.find("*/", i + 2)
            if end_comment == -1:
                raise ValueError("unterminated /* comment in migration")
            buf.append(" ")
            i = end_comment + 2
            continue
        if ch == ";":
            stmt = "".join(buf).strip()
            if stmt:
                parts.append(stmt)
                if len(parts) > MAX_STATEMENTS:
                    raise ValueError("migration has too many statements")
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if quote is not None:
        raise ValueError(f"unterminated {quote} literal in migration")
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
        if len(parts) > MAX_STATEMENTS:
            raise ValueError("migration has too many statements")
    return parts


def load_migrations() -> list[Migration]:
    if not MIGRATIONS_DIR.exists():
        return []
    paths = sorted(MIGRATIONS_DIR.glob("*.cypher"))
    if len(paths) > MAX_MIGRATIONS:
        raise ValueError(f"too many migration files: {len(paths)}")
    migrations: list[Migration] = []
    seen_folded: set[str] = set()
    for path in paths:
        folded = _identity_key(path.name)
        if folded in seen_folded:
            raise ValueError(f"duplicate migration id (case/skeleton-insensitive): {path.name}")
        seen_folded.add(folded)
        # lstat, not stat: a symlinked/FIFO *.cypher could point outside
        # the migrations dir or block forever; the old stat-then-read
        # also raced a growing file past the size cap. Read bounded.
        if not stat_module.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"migration is not a regular file: {path.name}")
        with path.open("rb") as fh:
            raw_bytes = fh.read(MAX_MIGRATION_BYTES + 1)
        if len(raw_bytes) > MAX_MIGRATION_BYTES:
            raise ValueError(f"migration file too large: {path.name}")
        raw = raw_bytes.decode("utf-8-sig")
        checksum = sha256(raw.encode("utf-8")).hexdigest()
        statements = _split_cypher(raw)
        migrations.append(Migration(migration_id=path.name, checksum=checksum, statements=statements))
    return migrations


def _driver_of(graphiti):
    # graphiti.driver is caller code: a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verbatim with its message (2026-12-17 probe). Sync surface,
    # no await point, so no genuine cancellation is swallowed.
    try:
        return graphiti.driver
    except BaseException:
        raise RuntimeError("migration driver unavailable") from None


def _exc_echo(exc) -> str:
    # str(exc) is caller code too: a hostile __str__ raising
    # KeyboardInterrupt(secret) escaped the error path itself.
    if not _real_isinstance(exc, Exception):
        # Forged BaseException text is never echoed, only its type.
        return f"<{safe_type_name(exc)}>"
    try:
        return _echo(str(exc))
    except BaseException:
        return f"<{safe_type_name(exc)}>"


async def _execute(driver, query, **kw):
    # A hung driver hung startup forever; cancelling mid-statement
    # leaves the honest 'applying' claim, never a false 'applied'.
    # Sync evaluation first, separately: bounded_await converts
    # BaseException inside the awaitable, but driver.execute_query(...)
    # itself is caller code -- a forged KeyboardInterrupt/SystemExit/
    # custom BaseException (or sync CancelledError masquerading as
    # outer cancellation) escaped verbatim (2026-12-17 probe).
    try:
        awaitable = driver.execute_query(query, **kw)
    except BaseException as exc:
        raise RuntimeError(
            f"migration driver query failed: {_exc_echo(exc)}") from None
    try:
        # bounded_await, not wait_for (2026-12-16 probe): a driver
        # swallowing CancelledError hung startup forever, and one
        # returning after the budget attested its forged/late result
        # (a migration could read as applied on a forged ledger row).
        # The abandoned call is discarded, never attested; a timeout
        # leaves the honest 'applying' claim, outcome unknown.
        return await bounded_await(awaitable, _DRIVER_TIMEOUT)
    except asyncio.CancelledError:
        raise
    except (TimeoutError, asyncio.TimeoutError):
        raise RuntimeError("migration driver query timed out") from None
    except Exception as exc:
        # Raw driver text carried the bolt URI with its password into
        # callers/logs (2026-12-16 probe); keep a bounded, redacted
        # detail so the failure stays diagnosable, never verbatim.
        raise RuntimeError(
            f"migration driver query failed: {_exc_echo(exc)}") from None


def _records(result) -> list:
    # result.records is caller code: a hostile property raising
    # BaseException(secret) escaped verbatim (2026-12-17 probe).
    try:
        records = getattr(result, "records", None)
    except BaseException:
        raise RuntimeError(
            "migration driver returned malformed records") from None
    if type(records) not in (list, tuple):
        raise RuntimeError("migration driver returned malformed records")
    return list(records)


def _rec_get(rec, key):
    # Dict records are read through the base class: a dict subclass
    # get()/__getitem__ forged a clean applied row over stored
    # 'applying' state. Driver Record objects keep their get(); their
    # values are exact-validated by callers. The get attribute/call is
    # caller code: BaseException(secret) escaped verbatim (probe).
    if _real_isinstance(rec, dict):
        return dict.get(rec, key)
    try:
        get = getattr(rec, "get", None)
        if not callable(get):
            raise RuntimeError("migration driver returned malformed record")
        return get(key)
    except RuntimeError:
        raise
    except BaseException:
        raise RuntimeError(
            "migration driver returned malformed record") from None


async def ensure_migrations_table(graphiti) -> None:
    driver = _driver_of(graphiti)
    await _execute(
        driver,
        """
        CREATE CONSTRAINT migration_id_unique IF NOT EXISTS
        FOR (m:Migration)
        REQUIRE m.migration_id IS UNIQUE
        """,
    )


async def _ledger(graphiti) -> dict[str, dict]:
    driver = _driver_of(graphiti)
    res = await _execute(
        driver,
        "MATCH (m:Migration) RETURN m.migration_id AS id, "
        "m.checksum AS checksum, m.status AS status, m.applied_at AS applied_at, "
        "m.content_checksum AS content_checksum",
    )
    ledger: dict[str, dict] = {}
    seen_folded: set[str] = set()
    for rec in _records(res):
        mid, checksum = _rec_get(rec, "id"), _rec_get(rec, "checksum")
        status, applied_at = _rec_get(rec, "status"), _rec_get(rec, "applied_at")
        content_checksum = _rec_get(rec, "content_checksum")
        # A padded/homoglyph legacy row never matches its migration file,
        # so the migration would claim fresh and re-run every statement.
        # Refuse the ledger honestly instead of guessing it is the same.
        # Exact plain values only: an EqStr status 'applying' satisfied
        # `in (None, 'applied')` and attested a partial migration.
        if not _is_canonical_migration_id(mid):
            raise RuntimeError(f"malformed migration ledger row id: {_echo(mid)}")
        if not _plain_or_none(checksum, max_len=128):
            raise RuntimeError(f"malformed migration ledger checksum for {mid}: {_echo(checksum)}")
        if not _plain_or_none(status, max_len=64):
            raise RuntimeError(f"malformed migration ledger status for {mid}: {_echo(status)}")
        if not _plain_or_none(content_checksum, max_len=128):
            raise RuntimeError(
                f"malformed migration ledger content_checksum for {mid}: "
                f"{_echo(content_checksum)}")
        if _real_isinstance(applied_at, str) and type(applied_at) is not str:
            raise RuntimeError(f"malformed migration ledger applied_at for {mid}")
        if mid in ledger or _identity_key(mid) in seen_folded:
            raise RuntimeError(f"duplicate migration ledger rows for {mid}")
        seen_folded.add(_identity_key(mid))
        ledger[mid] = {
            "checksum": checksum,
            "status": status,
            "applied_at": applied_at,
            "content_checksum": content_checksum,
        }
    return ledger


async def applied_migrations(graphiti) -> dict[str, str | None]:
    """Return the durable migration ledger as migration_id -> checksum.

    Only completed migrations count as applied: a row left in 'applying'
    state by a crashed/concurrent run is partial-unknown, not applied.
    Legacy rows (no status) count as applied.
    """
    return {
        mid: row["checksum"]
        for mid, row in (await _ledger(graphiti)).items()
        if row["status"] in (None, "applied")
    }

async def applied_migration_ids(graphiti) -> set[str]:
    """Backward-compatible ID-only view of the durable migration ledger."""
    return set((await applied_migrations(graphiti)).keys())


async def apply_migrations(graphiti, *, migrations: Iterable[Migration] | None = None) -> dict:
    """
    Идемпотентно применяет миграции из ./migrations/*.cypher.
    Записывает применённые миграции в узлы (:Migration {migration_id, checksum, applied_at}).

    Applied migration files are immutable: if the same migration_id is present
    with a different checksum (or a legacy ledger row has no checksum), fail
    closed before executing any migration statements.

    Each migration is claimed in the ledger (status='applying' + claim token)
    BEFORE its statements run and flipped to 'applied' only after all of
    them succeed. A crash or a concurrent process therefore leaves an
    honest partial-unknown claim that blocks re-execution, instead of the
    old behaviour: both processes saw "not applied", both ran every
    statement, and a retry after a mid-migration failure re-ran the
    already-executed prefix (duplicates for non-idempotent statements).
    """
    if migrations is not None and _real_isinstance(migrations, (str, bytes)):
        raise TypeError("migrations must be an iterable of Migration")
    if migrations is None:
        raw_migs = load_migrations()
    else:
        # Bounded pull: list() on an endless generator never reached
        # the cap check below.
        raw_migs = []
        try:
            for mig in migrations:
                raw_migs.append(mig)
                if len(raw_migs) > MAX_MIGRATIONS:
                    raise ValueError(f"too many migrations: >{MAX_MIGRATIONS}")
        except ValueError:
            raise
        except BaseException:
            # Hostile iterable: BaseException(secret) escaped verbatim
            # (2026-12-17 probe). Sync pull, no genuine cancellation.
            raise TypeError("migrations iterable failed") from None
    # Rebuild every migration from its stored fields: a subclass that
    # overrides __post_init__, or a frozen instance mutated via
    # object.__setattr__, otherwise executed unvalidated statements
    # under a forged checksum/id.
    all_migs = []
    for mig in raw_migs:
        if not _real_isinstance(mig, Migration):
            raise TypeError(f"not a Migration: <{safe_type_name(mig)}>")
        try:
            fields = (mig.migration_id, mig.checksum, mig.statements)
        except BaseException:
            # Subclass property raising BaseException(secret) escaped
            # verbatim (2026-12-17 probe).
            raise TypeError("migration fields unreadable") from None
        all_migs.append(
            Migration(
                migration_id=fields[0],
                checksum=fields[1],
                statements=fields[2],
            )
        )
    ids = [mig.migration_id for mig in all_migs]
    if len({_identity_key(mid) for mid in ids}) != len(ids):
        raise ValueError("duplicate migration_id in migration list")
    if ids != sorted(ids):
        raise ValueError("migrations must be in ascending migration_id order")
    if not all_migs:
        return {"applied": 0, "skipped": 0, "total": 0, "unknown_applied": []}

    await ensure_migrations_table(graphiti)
    ledger = await _ledger(graphiti)
    applied = {
        mid: row["checksum"]
        for mid, row in ledger.items()
        if row["status"] in (None, "applied")
    }
    ledger_folded = {_identity_key(mid): mid for mid in ledger}
    for mig in all_migs:
        twin = ledger_folded.get(_identity_key(mig.migration_id))
        if twin is not None and twin != mig.migration_id:
            # Ledger '001.CYPHER' applied + file renamed '001.cypher'
            # re-ran every statement as if fresh.
            raise RuntimeError(
                f"migration {mig.migration_id} differs only by case/skeleton from "
                f"ledger row {twin}; resolve manually instead of re-running"
            )
        row = ledger.get(mig.migration_id)
        if row is not None and row["status"] not in (None, "applied"):
            raise RuntimeError(
                f"migration {mig.migration_id} is in state {_echo(row['status'])}: "
                "a previous/concurrent run may have partially applied it; "
                "resolve the ledger row manually instead of re-running"
            )
        if mig.migration_id in applied and applied[mig.migration_id] != mig.checksum:
            raise RuntimeError(
                "migration checksum mismatch for "
                f"{mig.migration_id}: recorded={_echo(applied[mig.migration_id])} "
                f"current={_echo(mig.checksum)}"
            )
        if (row is not None and row["status"] in (None, "applied")
                and row.get("content_checksum")
                and row["content_checksum"] != mig.content_checksum):
            # The opaque checksum token was kept while the statements
            # changed: the recorded content digest refuses the skip.
            # Legacy rows without a content digest compare by token
            # only (documented residual, never a silent re-run).
            raise RuntimeError(
                "migration checksum mismatch for "
                f"{mig.migration_id}: recorded content does not match "
                "current statements")
    unknown_applied = sorted(set(applied) - set(ids))

    driver = _driver_of(graphiti)
    applied_count = 0
    skipped = 0
    for mig in all_migs:
        if mig.migration_id in applied:
            skipped += 1
            continue
        token = uuid4().hex
        claim = await _execute(
            driver,
            """
            MERGE (m:Migration {migration_id: $id})
            ON CREATE SET m.checksum = $checksum, m.status = 'applying',
                          m.claim_token = $token, m.claimed_at = $ts,
                          m.content_checksum = $content_checksum
            RETURN m.status AS status, m.claim_token AS claim_token,
                   m.checksum AS checksum,
                   m.content_checksum AS content_checksum
            """,
            id=mig.migration_id,
            checksum=mig.checksum,
            content_checksum=mig.content_checksum,
            token=token,
            ts=datetime.now(timezone.utc).isoformat(),
        )
        records = _records(claim)
        if not records:
            # No claim row came back: ownership is unproven, so running
            # the statements would be an unclaimed, unrecorded apply.
            raise RuntimeError(
                f"migration {mig.migration_id} claim returned no ledger row; "
                "not running its statements"
            )
        rec = records[0]
        claim_token = _rec_get(rec, "claim_token")
        claim_status = _rec_get(rec, "status")
        claim_checksum = _rec_get(rec, "checksum")
        claim_content = _rec_get(rec, "content_checksum")
        if not (
            _plain_or_none(claim_token, max_len=128)
            and _plain_or_none(claim_status, max_len=64)
            and _plain_or_none(claim_checksum, max_len=128)
            and _plain_or_none(claim_content, max_len=128)
        ):
            raise RuntimeError(
                f"migration {mig.migration_id} claim row is malformed; "
                "not running its statements"
            )
        if claim_token != token:
            if (claim_status in (None, "applied")
                    and claim_checksum == mig.checksum
                    and claim_content in (None, mig.content_checksum)):
                skipped += 1  # concurrent run finished it first
                continue
            raise RuntimeError(
                f"migration {mig.migration_id} was claimed by another run "
                f"(status={_echo(claim_status)}); not re-running its statements"
            )
        for stmt in mig.statements:
            await _execute(driver, stmt)
        flip = await _execute(
            driver,
            """
            MATCH (m:Migration {migration_id: $id, claim_token: $token})
            SET m.status = 'applied', m.applied_at = $ts
            REMOVE m.claim_token
            RETURN m.migration_id AS id
            """,
            id=mig.migration_id,
            token=token,
            ts=datetime.now(timezone.utc).isoformat(),
        )
        flip_records = _records(flip)
        flip_id = _rec_get(flip_records[0], "id") if flip_records else None
        if type(flip_id) is not str or flip_id != mig.migration_id:
            # Statements ran but the ledger flip matched nothing (claim
            # lost mid-run): report partial-unknown, never "applied".
            raise RuntimeError(
                f"migration {mig.migration_id} statements ran but the "
                "applied flip matched no ledger row; state is partial-unknown"
            )
        applied_count += 1

    return {
        "applied": applied_count,
        "skipped": skipped,
        "total": len(all_migs),
        "unknown_applied": unknown_applied,
    }
