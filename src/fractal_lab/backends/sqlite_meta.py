"""SQLite lab metadata store — ops/metadata only, not a graph authority."""

from __future__ import annotations

import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from fractal_lab.backends.base import BackendInfo, ValidationStatus

MAX_LABEL_CHARS = 200
MAX_NOTE_CHARS = 10_000
MAX_LIST_LIMIT = 10_000


def _clean_label(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be empty or blank")
    if len(cleaned) > MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {MAX_LABEL_CHARS} characters")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
           for ch in cleaned):
        raise ValueError(f"{field} must not contain control/format characters")
    for token in cleaned.replace("-", " ").replace("_", " ").split():
        # Cyrillic look-alike inside a Latin token (or vice versa) mints a
        # parallel ledger identity that renders identically.
        if (any("\u0400" <= ch <= "\u04ff" for ch in token)
                and any(ch.isascii() and ch.isalpha() for ch in token)):
            raise ValueError(f"{field} must not mix Cyrillic and Latin in one token")
    return cleaned


class SqliteLabMeta:
    """stdlib sqlite3 helper for lab run metadata.

    ``info().status`` is a path-level ledger claim (backed by lab smoke tests),
    not proof that this particular connection has been exercised.
    """

    def __init__(self, path: str | Path) -> None:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("database path must be a non-empty string or Path")
        if any(unicodedata.category(ch) == "Cs" for ch in str(path)):
            raise ValueError("database path must not contain lone surrogates")
        self.path = Path(path)
        self._conn: sqlite3.Connection | None = None

    def info(self) -> BackendInfo:
        return BackendInfo(
            name="sqlite",
            role="lab ops/metadata (not graph authority)",
            status=ValidationStatus.SMOKE_TESTED,
            notes="Path-level smoke claim; stdlib sqlite3; no Neo4j/Graphiti claims",
        )

    def connect(self) -> None:
        if self._conn is not None:
            raise RuntimeError("SqliteLabMeta is already connected; close() first")
        if self.path.is_dir():
            raise ValueError(f"database path is a directory: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # busy_timeout: a second lab process holding the write lock should
        # make us wait briefly, not fail the run record outright.
        self._conn = sqlite3.connect(str(self.path), timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA busy_timeout = 5000")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SqliteLabMeta":
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteLabMeta is not connected; call connect() first")
        return self._conn

    def ensure_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lab_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                backend TEXT NOT NULL,
                status TEXT NOT NULL,
                note TEXT,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        self.conn.commit()

    def record_run(self, backend: str, status: str, note: str = "") -> int:
        """Record one lab run. Labels/note are validated, never coerced:
        an unbounded note (5 MB probe) or an int backend used to be stored
        verbatim, bloating or corrupting the metadata ledger."""
        clean_backend = _clean_label(backend, "backend")
        clean_status = _clean_label(status, "status")
        if not isinstance(note, str):
            raise ValueError(f"note must be a string, got {type(note).__name__}")
        if len(note) > MAX_NOTE_CHARS:
            raise ValueError(f"note exceeds {MAX_NOTE_CHARS} characters")
        if any(unicodedata.category(ch) in ("Cf", "Cs", "Zl", "Zp")
               or (unicodedata.category(ch) == "Cc" and ch not in "\n\t")
               for ch in note):
            # Surrogates crashed sqlite encoding; bidi/zero-width spoofs
            # the ledger rendering. Plain newlines/tabs stay legal.
            raise ValueError("note must not contain format/control characters")
        self.ensure_schema()
        cur = self.conn.execute(
            "INSERT INTO lab_runs (backend, status, note) VALUES (?, ?, ?)",
            (clean_backend, clean_status, note),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def list_runs(self, limit: int = 1000) -> list[dict[str, Any]]:
        """Most recent ``limit`` runs, oldest first within that window.

        Bounded: the previous unbounded ``fetchall`` loaded the whole ledger
        into memory however large it grew.
        """
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {type(limit).__name__}")
        if not 1 <= limit <= MAX_LIST_LIMIT:
            raise ValueError(f"limit must be within 1..{MAX_LIST_LIMIT}")
        self.ensure_schema()
        rows = self.conn.execute(
            "SELECT id, backend, status, note, created_at FROM lab_runs "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]
