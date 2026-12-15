from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Iterable
from uuid import uuid4

from core.text_utils import is_mixed_script_identifier


MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "migrations"


MAX_MIGRATION_BYTES = 1_000_000
MAX_MIGRATIONS = 1000
MAX_STATEMENTS = 1000


def _is_canonical_migration_id(mid) -> bool:
    # Bidi/zero-width/homoglyph ids render as an existing migration yet
    # ledger-match as a different one, so its statements would re-run.
    return (
        isinstance(mid, str)
        and bool(mid.strip())
        and mid == mid.strip()
        and len(mid) <= 255
        and "/" not in mid
        and "\\" not in mid
        and not any(ch.isspace() for ch in mid)
        and not any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in mid)
        and not is_mixed_script_identifier(mid)
    )


@dataclass(frozen=True)
class Migration:
    migration_id: str
    checksum: str
    statements: tuple[str, ...]

    def __post_init__(self) -> None:
        mid = self.migration_id
        if not _is_canonical_migration_id(mid):
            raise ValueError(f"invalid migration_id: {mid!r}")
        if (
            not isinstance(self.checksum, str)
            or not self.checksum.strip()
            or self.checksum != self.checksum.strip()
            or len(self.checksum) > 128
            or any(unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in self.checksum)
        ):
            raise ValueError(f"invalid migration checksum for {mid}")
        if isinstance(self.statements, (str, bytes)) or not isinstance(
            self.statements, (list, tuple)
        ):
            raise TypeError(f"migration {mid} statements must be a list of strings")
        if len(self.statements) > MAX_STATEMENTS:
            raise ValueError(f"migration {mid} has too many statements")
        cleaned = []
        for stmt in self.statements:
            if not isinstance(stmt, str) or not stmt.strip():
                raise ValueError(f"migration {mid} has an empty/non-string statement")
            cleaned.append(stmt.strip())
        # Tuple, not list: a frozen dataclass holding a shared list let
        # callers append empty/non-string/unbounded statements after
        # validation, and apply_migrations would execute them verbatim.
        object.__setattr__(self, "statements", tuple(cleaned))


def _split_cypher(text: str) -> list[str]:
    """Split Cypher on top-level ';' only.

    Semicolons and comment markers inside '...', "..." or `...` literals are
    data, not syntax: the old line-based splitter merged two statements on
    one line into one query and silently deleted '//' lines inside string
    literals, so the checksum attested text the graph never received.
    Comments outside literals are dropped. Unterminated literal/comment is
    an error, never a silently truncated migration.
    """
    if not isinstance(text, str):
        raise TypeError("migration text must be a string")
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
        if path.name.casefold() in seen_folded:
            raise ValueError(f"duplicate migration id (case-insensitive): {path.name}")
        seen_folded.add(path.name.casefold())
        if path.stat().st_size > MAX_MIGRATION_BYTES:
            raise ValueError(f"migration file too large: {path.name}")
        raw = path.read_text(encoding="utf-8-sig")
        checksum = sha256(raw.encode("utf-8")).hexdigest()
        statements = _split_cypher(raw)
        migrations.append(Migration(migration_id=path.name, checksum=checksum, statements=statements))
    return migrations


async def ensure_migrations_table(graphiti) -> None:
    driver = graphiti.driver
    await driver.execute_query(
        """
        CREATE CONSTRAINT migration_id_unique IF NOT EXISTS
        FOR (m:Migration)
        REQUIRE m.migration_id IS UNIQUE
        """
    )


async def _ledger(graphiti) -> dict[str, dict]:
    driver = graphiti.driver
    res = await driver.execute_query(
        "MATCH (m:Migration) RETURN m.migration_id AS id, "
        "m.checksum AS checksum, m.status AS status, m.applied_at AS applied_at"
    )
    ledger: dict[str, dict] = {}
    for rec in res.records:
        mid, checksum = rec["id"], rec["checksum"]
        # A padded/homoglyph legacy row never matches its migration file,
        # so the migration would claim fresh and re-run every statement.
        # Refuse the ledger honestly instead of guessing it is the same.
        if not _is_canonical_migration_id(mid):
            raise RuntimeError(f"malformed migration ledger row id: {mid!r}")
        if checksum is not None and not isinstance(checksum, str):
            raise RuntimeError(f"malformed migration ledger checksum for {mid}: {checksum!r}")
        if mid in ledger:
            raise RuntimeError(f"duplicate migration ledger rows for {mid}")
        ledger[mid] = {
            "checksum": checksum,
            "status": rec.get("status") if hasattr(rec, "get") else None,
            "applied_at": rec.get("applied_at") if hasattr(rec, "get") else None,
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
    if migrations is not None and isinstance(migrations, (str, bytes)):
        raise TypeError("migrations must be an iterable of Migration")
    all_migs = list(migrations) if migrations is not None else load_migrations()
    if len(all_migs) > MAX_MIGRATIONS:
        raise ValueError(f"too many migrations: {len(all_migs)}")
    ids = []
    for mig in all_migs:
        if not isinstance(mig, Migration):
            raise TypeError(f"not a Migration: {mig!r}")
        ids.append(mig.migration_id)
    if len(set(ids)) != len(ids):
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
    for mig in all_migs:
        row = ledger.get(mig.migration_id)
        if row is not None and row["status"] not in (None, "applied"):
            raise RuntimeError(
                f"migration {mig.migration_id} is in state {row['status']!r}: "
                "a previous/concurrent run may have partially applied it; "
                "resolve the ledger row manually instead of re-running"
            )
        if mig.migration_id in applied and applied[mig.migration_id] != mig.checksum:
            raise RuntimeError(
                "migration checksum mismatch for "
                f"{mig.migration_id}: recorded={applied[mig.migration_id]!r} "
                f"current={mig.checksum!r}"
            )
    unknown_applied = sorted(set(applied) - set(ids))

    driver = graphiti.driver
    applied_count = 0
    skipped = 0
    for mig in all_migs:
        if mig.migration_id in applied:
            skipped += 1
            continue
        token = uuid4().hex
        claim = await driver.execute_query(
            """
            MERGE (m:Migration {migration_id: $id})
            ON CREATE SET m.checksum = $checksum, m.status = 'applying',
                          m.claim_token = $token, m.claimed_at = $ts
            RETURN m.status AS status, m.claim_token AS claim_token,
                   m.checksum AS checksum
            """,
            id=mig.migration_id,
            checksum=mig.checksum,
            token=token,
            ts=datetime.now(timezone.utc).isoformat(),
        )
        records = list(getattr(claim, "records", []) or [])
        if not records:
            # No claim row came back: ownership is unproven, so running
            # the statements would be an unclaimed, unrecorded apply.
            raise RuntimeError(
                f"migration {mig.migration_id} claim returned no ledger row; "
                "not running its statements"
            )
        rec = records[0]
        if rec.get("claim_token") != token:
            if rec.get("status") in (None, "applied") and rec.get("checksum") == mig.checksum:
                skipped += 1  # concurrent run finished it first
                continue
            raise RuntimeError(
                f"migration {mig.migration_id} was claimed by another run "
                f"(status={rec.get('status')!r}); not re-running its statements"
            )
        for stmt in mig.statements:
            await driver.execute_query(stmt)
        flip = await driver.execute_query(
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
        if not list(getattr(flip, "records", []) or []):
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
