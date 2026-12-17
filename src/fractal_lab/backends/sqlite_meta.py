"""SQLite lab metadata store — ops/metadata only, not a graph authority."""

from __future__ import annotations

import sqlite3
import unicodedata
from pathlib import Path
from typing import Any

from fractal_lab.backends.base import (
    BackendInfo, ValidationStatus, has_mixed_latin_token, safe_type_name,
    skeleton_key,
)

MAX_LABEL_CHARS = 200
MAX_NOTE_CHARS = 10_000
MAX_LIST_LIMIT = 10_000

# Blank-rendering glyphs whose category looks ordinary (So/Lo/Mn), plus
# private-use (Co) and noncharacter (Cn): "sqlite\u2800" renders exactly
# as "sqlite" while minting a parallel ledger partition, and an
# invisible-only label attests a run that looks unattributed.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


# Mc viramas / musical stems render as nothing on a Latin base, and Me
# enclosing marks only decorate it: "ladybug\ua9c0" minted a parallel
# ledger partition. Visible Mc (e.g. U+093E) stays legal.
# Mirror of core.text_utils.MC_VIRAMA_GLYPHS (16): this module is
# standalone (no core import), so the set is copied in full and
# pinned by tests/test_mc_virama_outer_layers_hardening.py.
_MC_VIRAMAS = frozenset(
    "\ua953\ua9c0\u1b44\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"
)


def _is_invisible(ch: str) -> bool:
    return (ch in _BLANK_GLYPHS
            or ch in _FORMAT_MN
            or ch in _MC_VIRAMAS
            or unicodedata.category(ch) in ("Co", "Cn", "Me"))


def _is_variation_selector(ch: str) -> bool:
    return "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"


def _real_isinstance(value: object, types: type | tuple[type, ...]) -> bool:
    """isinstance by real type: a hostile ``__class__`` property must not
    raise (verbatim, secret included) or spoof str/int/Path here -- a
    spoofed Path was accepted and minted a ledger file named by the
    object's repr (probed 2026-12-17). Honest subclasses still pass
    and are read via the base class."""
    return issubclass(type(value), types)


def _plain(value: str) -> str:
    # A str subclass can lie in strip()/len() and forge a clean label or
    # an in-bounds note over different stored characters; rebuild from
    # storage so validation and the ledger see the same text.
    return str.__str__(value)


def _clean_label(value: object, field: str) -> str:
    if not _real_isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {safe_type_name(value)}")
    cleaned = unicodedata.normalize("NFC", _plain(value)).strip()
    if not cleaned:
        raise ValueError(f"{field} must not be empty or blank")
    # NFKC-compatibility twins (fullwidth/math-bold/circled/ligature/
    # superscript/micro) render as the plain backend/status yet mint a
    # parallel ledger partition; refuse, never fold (gateway rule).
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        raise ValueError(f"{field} is an NFKC twin of another label")
    if len(cleaned) > MAX_LABEL_CHARS:
        raise ValueError(f"{field} exceeds {MAX_LABEL_CHARS} characters")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
           or (ch != " " and unicodedata.category(ch) == "Zs")
           or _is_invisible(ch) or _is_variation_selector(ch)
           for ch in cleaned):
        # Non-ASCII Zs: U+1680 OGHAM SPACE MARK survives NFKC (other
        # Zs fold and already fail above), so "a\u1680b" was recorded
        # beside "a b" as a second ledger partition rendering as one
        # (probed 2026-12-17); skeleton_key does not fold it either.
        raise ValueError(f"{field} must not contain control/format characters")
    if not any(unicodedata.category(ch)[0] in "LN"
               or unicodedata.category(ch) == "So" for ch in cleaned):
        # Combining-mark-only / punctuation-only labels render as blank
        # or near-blank ledger identities; "$"/"€" (Sc) attested a
        # phantom run, while "$100" and "☀" stay legal.
        raise ValueError(f"{field} must contain a visible letter, number or symbol")
    if has_mixed_latin_token(cleaned):
        # Any non-Latin look-alike inside a Latin token (Greek "sql\u03b9te",
        # " \u03bfk", Cherokee/Coptic beside Latin) mints a parallel ledger
        # partition that renders as the honest label; the old check saw
        # Cyrillic only (probed 2026-12-16).
        raise ValueError(f"{field} must not mix Latin and non-Latin letters in one token")
    return cleaned


class SqliteLabMeta:
    """stdlib sqlite3 helper for lab run metadata.

    ``info().status`` is a path-level ledger claim (backed by lab smoke tests),
    not proof that this particular connection has been exercised.
    """

    def __init__(self, path: str | Path) -> None:
        if not _real_isinstance(path, (str, Path)):
            raise ValueError("database path must be a non-empty string or Path")
        plain_path = _plain(path) if _real_isinstance(path, str) else str(path)
        if not plain_path.strip():
            raise ValueError("database path must be a non-empty string or Path")
        if any(unicodedata.category(ch) == "Cs" for ch in plain_path):
            raise ValueError("database path must not contain lone surrogates")
        if any(_is_invisible(ch) or _is_variation_selector(ch)
               or unicodedata.category(ch) == "Cc"
               or (ch != " " and unicodedata.category(ch) == "Zs")
               for ch in plain_path):
            # "meta\u2800.db" is a second ledger file rendering as the
            # honest one; runs recorded there vanish from the real ledger.
            # Same for "meta\u1680.db" (Ogham space, NFKC-stable), and a
            # newline in the path forges log lines wherever it is printed
            # (probed 2026-12-17). Variation selectors stay legal in
            # notes ("❤️"), not paths; a plain ASCII space stays legal.
            raise ValueError("database path must not contain invisible characters")
        self.path = Path(plain_path)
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
        if not _real_isinstance(note, str):
            raise ValueError(f"note must be a string, got {safe_type_name(note)}")
        note = _plain(note)
        if len(note) > MAX_NOTE_CHARS:
            raise ValueError(f"note exceeds {MAX_NOTE_CHARS} characters")
        if any(unicodedata.category(ch) in ("Cf", "Cs", "Zl", "Zp")
               or (unicodedata.category(ch) == "Cc" and ch not in "\n\t")
               or _is_invisible(ch)
               for ch in note):
            # Surrogates crashed sqlite encoding; bidi/zero-width spoofs
            # the ledger rendering. Plain newlines/tabs stay legal.
            raise ValueError("note must not contain format/control characters")
        self.ensure_schema()
        # A differently-spelled visual twin of an existing label
        # ("l1" after "I1", "SQLite" after "sqlite", "B0" after "Bo")
        # would split the ledger into two partitions that render as
        # one; refuse the second spelling, never fold it. Lab-scale
        # distinct-label scan, same stance as the Ladybug name scan.
        for column, clean in (("backend", clean_backend), ("status", clean_status)):
            existing = self.conn.execute(
                f"SELECT DISTINCT {column} FROM lab_runs LIMIT 10001"
            ).fetchall()
            for row in existing:
                other = row[0]
                if (_real_isinstance(other, str) and other != clean
                        and skeleton_key(other) == skeleton_key(clean)):
                    raise ValueError(
                        f"{column} {clean!r} is a visual twin of existing {other!r}")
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
        if _real_isinstance(limit, bool) or not _real_isinstance(limit, int):
            raise ValueError(f"limit must be an integer, got {safe_type_name(limit)}")
        # Plain int from storage: an int subclass can lie in __le__/__index__
        # and widen the bounded window past MAX_LIST_LIMIT.
        limit = int.__int__(limit)
        if not 1 <= limit <= MAX_LIST_LIMIT:
            raise ValueError(f"limit must be within 1..{MAX_LIST_LIMIT}")
        self.ensure_schema()
        rows = self.conn.execute(
            "SELECT id, backend, status, note, created_at FROM lab_runs "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]
