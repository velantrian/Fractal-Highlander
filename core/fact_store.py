"""Ordinary write path for agent facts with recipient metadata.

Until 2026-12-16 the recipient gate stood on the live agent packet,
but allowed_recipients/observed_by could only be set by hand on a
test record: real ingest wrote no audience, so every stored fact was
owner-only (fail-closed, but "wife yes, travel agent no" could not
survive a restart). This store is the minimal honest write path:
the owner writes a fact once, with its audience, grants/revokes a
recipient through the same path, and records() hands the agent
exactly the CorpusRecords the gate already checks. Legacy writes
without an audience stay owner-only.

Fact ids are scoped to their owner (composite owner_id+fact_id key):
a global fact_id namespace let one owner probe another owner's ids
("duplicate fact_id" revealed the fact existed) and squat them.
Stores created with the old global key are migrated in place on open.

SQLite is a replaceable tool here, not the foundation: the contract
is write-with-audience -> restart -> gated packet -> revoke -> next
packet drops the fact. Audience metadata is validated by
core.access_gate on write and again on read, so a tampered row
(forged recipient twin in the DB) fails closed instead of opening.
"""
from __future__ import annotations

import json
import os
import sqlite3
import unicodedata
import uuid
from pathlib import Path, PosixPath, WindowsPath

from core.access_gate import MemoryFact, validate_people, validate_plain_id
from core.access_gate import _check_fact_cross
from core.access_gate import _identity_key as _person_identity_key
from core.agent_v6 import CorpusRecord
from core.text_utils import (MC_VIRAMA_GLYPHS, strict_json_float,
                             strip_invisible_glyphs)
from core.text_utils import _MC_VIRAMAS as _MC_VIRAMA_NATIVE_RANGES
from core.verifier import Source

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    fact_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    text TEXT NOT NULL,
    allowed_recipients TEXT NOT NULL DEFAULT '[]',
    observed_by TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (owner_id, fact_id)
)
"""

# Pre-2026-12-16 schema: fact_id was globally unique, so a duplicate-id
# error told a foreign owner the id existed (cross-owner oracle) and
# let them squat ids. Recognised exactly, then migrated in place.
_LEGACY_SCHEMA = """
CREATE TABLE facts (
    fact_id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    text TEXT NOT NULL,
    allowed_recipients TEXT NOT NULL DEFAULT '[]',
    observed_by TEXT NOT NULL DEFAULT '[]'
)
"""


_MAX_RECORDS = 100_000
_COLUMNS = ["fact_id", "owner_id", "text",
            "allowed_recipients", "observed_by"]

# Preload caps, enforced in SQL (CASE WHEN length(col)<=cap THEN col
# END): a tampered row's oversized value must never enter Python
# whole before the domain caps refuse it -- a 50MB text/audience row
# peaked at 47-95MB on read (probe 2026-12-16). NULL from the CASE
# is a domain ValueError, fail closed. Caps mirror the domain:
# fact_id <= 256 and text <= 200_000 (access_gate _MAX_ID/_MAX_TEXT).
# Audience JSON: a legitimate json.dumps of 1000 people with ids
# <= 256 chars, ensure_ascii escaping every non-ASCII char to
# \uXXXX (6 chars), is at most ~1000 x (256x6 + quotes/comma)
# ~= 1.54M chars; 2_000_000 keeps that readable with headroom.
# No aggregate/streaming budget: records() returns a list by
# contract, so total size stays bounded by _MAX_RECORDS x caps.
_MAX_ID = 256
_MAX_TEXT = 200_000
_MAX_AUDIENCE_JSON = 2_000_000


def _stored_people(raw, what):
    """Strict stored audience: a JSON list of ids, nothing else.

    tuple(json.loads(...)) let a tampered row open a fact:
    '{"wife":1}' became ('wife',) via dict keys and '"wife"'
    corrupted the audience to single-letter recipients, while the
    module promised tampered rows fail closed (probed 2026-12-16).
    """
    if type(raw) is not str:
        raise ValueError(f"fact_store: stored {what} is not text")
    def _no_constants(name):
        # NaN/Infinity are not JSON (probe 2026-12-17 parity); the
        # list-of-str gate refused them, but only after parsing.
        raise ValueError("non-JSON constant in stored audience")

    try:
        parsed = json.loads(raw, parse_constant=_no_constants,
                            parse_float=strict_json_float)
    except (ValueError, RecursionError):
        raise ValueError(
            f"fact_store: stored {what} is not valid JSON") from None
    if type(parsed) is not list or not all(type(p) is str for p in parsed):
        raise ValueError(f"fact_store: stored {what} is not a list of ids")
    return validate_people(tuple(parsed), what)


_BIDI_CONTROLS = frozenset("\u202a\u202b\u202c\u202d\u202e"
                           "\u2066\u2067\u2068\u2069")
_LEGIT_JOINERS = frozenset("\u200c\u200d\ufe0e\ufe0f")


def _fact_text(text) -> None:
    """Refuse invisible payload in fact text, as channel _text does.

    MemoryFact only required a visible base, so bidi-override, tag-
    block and ZWSP payload was stored raw and handed to the agent
    (probe 2026-12-16): the reader saw one fact, the model another.
    Legit joiners (family emoji, Persian ZWNJ), VS15/VS16 and native
    MC viramas stay legal within the same run/budget caps.
    """
    if type(text) is not str:
        # A tampered row can store a BLOB in the TEXT column (affinity
        # converts numbers, never blobs): iterating it fed ints to
        # unicodedata.category and records() died with a raw TypeError
        # instead of the promised fail-closed ValueError (probe
        # 2026-12-17). Audience columns already refuse non-text.
        raise ValueError("fact_store: stored text is not text")
    # Cn (unassigned) too, mirroring channel _text (2026-12-17 probe:
    # 825,279 Cn codepoints were accepted mid-fact): no glyph at all,
    # a hidden-payload carrier the reader cannot see but the model
    # receives verbatim. Visible U+FFFD / U+1680 stay legal, as there.
    if any(unicodedata.category(c) in ("Cs", "Cn")
           or c in _BIDI_CONTROLS
           or (unicodedata.category(c) == "Cc" and c not in "\t\n\r")
           for c in text):
        raise ValueError("fact_store: text has invisible payload")
    if strip_invisible_glyphs(text) != text:
        payload = {c for c in set(text)
                   if c not in _LEGIT_JOINERS
                   and c not in MC_VIRAMA_GLYPHS
                   and not strip_invisible_glyphs(c)}
        if payload:
            raise ValueError("fact_store: text has invisible payload")
        prev = ""
        for c in text:
            native = _MC_VIRAMA_NATIVE_RANGES.get(c)
            if native is not None and not (
                    prev and native[0] <= ord(prev) <= native[1]):
                raise ValueError("fact_store: text has invisible payload")
            prev = c
    joiners = visible = joiner_run = mark_run = 0
    for i, c in enumerate(text):
        if c in _LEGIT_JOINERS:
            joiners += 1
            joiner_run += 1
            mark_run = 0
            prev = text[i - 1] if i else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if joiner_run > 2 or not prev or prev.isspace() \
                    or (c in "\u200c\u200d" and (not nxt or nxt.isspace())
                        and unicodedata.category(prev) != "Mn"):
                raise ValueError("fact_store: text has invisible payload")
        elif unicodedata.category(c).startswith("M"):
            mark_run += 1
            joiner_run = 0
            if mark_run > 8 or i == 0:
                raise ValueError("fact_store: text has invisible payload")
        else:
            joiner_run = mark_run = 0
            if not c.isspace():
                visible += 1
    if joiners > max(4, visible):
        raise ValueError("fact_store: text has invisible payload")


class FactStore:
    """Durable fact+audience store feeding the gated agent packet."""

    def __init__(self, path) -> None:
        # Exact types only: a Path subclass overriding __str__ to
        # ":memory:" silently sent facts to memory instead of the
        # named file (checker probe 2026-12-16). PosixPath/WindowsPath
        # are the concrete types Path() actually constructs.
        if type(path) not in (str, Path, PosixPath, WindowsPath):
            raise ValueError("fact_store: path must be str or Path")
        raw = str(path)
        if not raw:
            raise ValueError("fact_store: path must not be empty")
        self._memory = raw == ":memory:"
        self._closed = False
        if not self._memory:
            # Facts are secrets: a symlinked/directory store, or one
            # left world-readable, leaks them outside the gate.
            # Refuse/tighten *before* connect: chmod after connect left
            # an existing 0644 store readable through schema attestation
            # and the legacy migration copy, a new store was created by
            # sqlite under the process umask and tightened afterwards,
            # and the post-connect sidecar refusal leaked the open
            # connection (one fd per refused open, probed 2026-12-16).
            if os.path.islink(raw) or os.path.isdir(raw):
                raise ValueError("fact_store: path must be a plain file")
            for suffix in ("-wal", "-shm", "-journal"):
                if os.path.islink(raw + suffix):
                    raise ValueError(
                        "fact_store: sidecar must not be a symlink")
            try:
                if os.path.exists(raw):
                    os.chmod(raw, 0o600)
                    for suffix in ("-wal", "-shm", "-journal"):
                        side = raw + suffix
                        try:
                            if os.path.exists(side):
                                os.chmod(side, 0o600)
                        except FileNotFoundError:
                            pass  # transient sidecar vanished mid-open
                else:
                    # Pre-create owner-only (empty file is a valid empty
                    # SQLite DB); O_EXCL so a racing symlink/file is
                    # re-judged below, never followed blindly.
                    fd = os.open(raw, os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                                 0o600)
                    os.close(fd)
            except FileExistsError:
                if os.path.islink(raw) or os.path.isdir(raw):
                    raise ValueError(
                        "fact_store: path must be a plain file") from None
                try:
                    os.chmod(raw, 0o600)
                except OSError as exc:
                    raise ValueError(
                        f"fact_store: cannot open store: {exc}") from None
            except OSError as exc:
                raise ValueError(
                    f"fact_store: cannot open store: {exc}") from None
        self._conn = None
        try:
            self._conn = sqlite3.connect(raw)
            self._create_or_migrate()
            self._attest_schema()
        except sqlite3.Error as exc:
            if self._conn is not None:
                self._conn.close()
            raise ValueError(f"fact_store: cannot open store: {exc}") from None
        except BaseException:
            if self._conn is not None:
                self._conn.close()
            raise

    def _schema_objects(self):
        return self._conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_autoindex_%'").fetchall()

    @staticmethod
    def _normalised(sql) -> str:
        return " ".join((sql or "").split())

    def _create_or_migrate(self) -> None:
        objects = self._schema_objects()
        if not objects:
            self._conn.execute(_SCHEMA)
            self._conn.commit()
            return
        if len(objects) == 1 and objects[0][:2] == ("table", "facts") \
                and self._normalised(objects[0][2]) == \
                self._normalised(_LEGACY_SCHEMA):
            # Owner-scoping migration, atomic: copy every row into the
            # composite-key table, then swap names. A crash or a locked
            # database leaves the legacy store untouched, not half-copied.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    _SCHEMA.replace("CREATE TABLE IF NOT EXISTS facts",
                                    "CREATE TABLE facts_owner_scoped"))
                self._conn.execute(
                    "INSERT INTO facts_owner_scoped "
                    "SELECT fact_id, owner_id, text, allowed_recipients, "
                    "observed_by FROM facts")
                self._conn.execute("DROP TABLE facts")
                self._conn.execute(
                    "ALTER TABLE facts_owner_scoped RENAME TO facts")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        # Any other shape is judged by _attest_schema (refused there).

    def _attest_schema(self) -> None:
        # A hostile trigger/view/extra column in a tampered DB could
        # rewrite the audience on the next grant; refuse any schema
        # beyond the one table this store creates.
        objects = self._conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE name NOT LIKE 'sqlite_autoindex_%'").fetchall()
        # Exact schema, not just names: COLLATE NOCASE merged case-twin
        # owners, INTEGER affinity merged "001"/"1", a missing PK
        # allowed duplicate fact_ids and a CHECK made grant crash raw
        # (checker probe 2026-12-16).
        expected = " ".join(_SCHEMA.replace(
            "CREATE TABLE IF NOT EXISTS", "CREATE TABLE").split())
        # RENAME (the owner-scoping migration) quotes the table name
        # in the stored SQL; that spelling is the same schema.
        actual = " ".join((objects[0][2] or "").split()).replace(
            'CREATE TABLE "facts"', "CREATE TABLE facts") if objects else ""
        if len(objects) != 1 or objects[0][:2] != ("table", "facts") \
                or actual != expected:
            raise ValueError("fact_store: unexpected schema objects")
        columns = [row[1] for row in
                   self._conn.execute("PRAGMA table_info(facts)")]
        if columns != _COLUMNS:
            raise ValueError("fact_store: unexpected facts columns")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._conn.close()

    def _require_open(self) -> None:
        if self._closed:
            raise ValueError("fact_store: store is closed")

    def __enter__(self) -> "FactStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def write_fact(self, owner_id, text, *, allowed_recipients=(),
                   observed_by=(), fact_id=None) -> str:
        """Write a fact with its audience; returns the fact_id.

        Validation is MemoryFact's: forged recipient/observer ids,
        duplicates and empty text raise before anything is stored.
        """
        self._require_open()
        fid = fact_id if fact_id is not None else f"F-{uuid.uuid4().hex[:16]}"
        fact = MemoryFact(fid, owner_id, text,
                          tuple(allowed_recipients) if type(
                              allowed_recipients) in (list, tuple)
                          else allowed_recipients,
                          tuple(observed_by) if type(observed_by) in (
                              list, tuple) else observed_by)
        _fact_text(fact.text)
        try:
            # Count under BEGIN IMMEDIATE, like grant/revoke: records()
            # refuses past _MAX_RECORDS and there is no delete path, so
            # an uncapped write let the 100001st fact brick the owner's
            # packet forever (checker probe 2026-12-16). Refuse here,
            # while the store is still readable.
            self._conn.execute("BEGIN IMMEDIATE")
            count = self._conn.execute(
                "SELECT COUNT(*) FROM facts WHERE owner_id=?",
                (fact.owner_id,)).fetchone()[0]
            if count >= _MAX_RECORDS:
                self._conn.rollback()
                raise ValueError(
                    "fact_store: too many stored facts for owner")
            self._conn.execute(
                "INSERT INTO facts VALUES (?,?,?,?,?)",
                (fact.fact_id, fact.owner_id, fact.text,
                 json.dumps(list(fact.allowed_recipients)),
                 json.dumps(list(fact.observed_by))))
            self._conn.commit()
        except sqlite3.IntegrityError:
            # Roll back: a failed insert left the implicit transaction
            # open, so the next BEGIN IMMEDIATE (grant/revoke) died
            # with "cannot start a transaction within a transaction".
            # Owner-scoped key: this can only be the caller's own id,
            # never evidence about another owner's fact. The id is not
            # echoed: a secret-shaped fact_id landed verbatim in the
            # exception (probe 2026-12-16).
            self._rollback_quietly()
            raise ValueError("fact_store: duplicate fact_id") from None
        except sqlite3.Error as exc:
            # e.g. "database is locked" or cross-thread use
            # (ProgrammingError): an honest domain error, never a raw
            # driver exception leaking the storage layer. Rollback
            # must be quiet: on the cross-thread path rollback itself
            # raises ProgrammingError and used to replace the domain
            # error with the raw one (probe 2026-12-16).
            self._rollback_quietly()
            raise ValueError(
                f"fact_store: cannot write fact: {exc}") from None
        except BaseException:
            # As _change_audience: a BaseException mid-write (cancel,
            # KeyboardInterrupt) left the transaction open and the
            # next write died inside it (probe 2026-12-16).
            self._rollback_quietly()
            raise
        return fact.fact_id

    def _rollback_quietly(self) -> None:
        try:
            self._conn.rollback()
        except sqlite3.Error:
            pass  # no transaction, or a connection this thread may not touch

    def _audience(self, owner_id, fact_id):
        row = self._conn.execute(
            "SELECT CASE WHEN length(allowed_recipients)<=? "
            "THEN allowed_recipients END, "
            "CASE WHEN length(observed_by)<=? THEN observed_by END "
            "FROM facts WHERE fact_id=? AND owner_id=?",
            (_MAX_AUDIENCE_JSON, _MAX_AUDIENCE_JSON,
             fact_id, owner_id)).fetchone()
        if row is None:
            return None
        if row[0] is None or row[1] is None:
            # Over the preload cap (columns are NOT NULL): refuse
            # without ever loading the oversized value.
            raise ValueError(
                "fact_store: stored audience exceeds size cap")
        return (_stored_people(row[0], "allowed_recipients"),
                _stored_people(row[1], "observed_by"))

    def _set_audience(self, owner_id, fact_id, allowed, observed) -> bool:
        cur = self._conn.execute(
            "UPDATE facts SET allowed_recipients=?, observed_by=? "
            "WHERE fact_id=? AND owner_id=?",
            (json.dumps(list(allowed)), json.dumps(list(observed)),
             fact_id, owner_id))
        return cur.rowcount == 1

    def _change_audience(self, owner_id, fact_id, recipient, grant) -> bool:
        # Validate every id before touching the DB: a forged type
        # used to crash with a raw sqlite binding error, and a
        # padded twin silently matched nothing.
        self._require_open()
        owner_id = validate_plain_id(owner_id, "owner_id")
        fact_id = validate_plain_id(fact_id, "fact_id")
        recipient = validate_people((recipient,), "recipient")[0]
        # Read-modify-write under BEGIN IMMEDIATE: two connections
        # granting/revoking concurrently must not lose an update or
        # resurrect a revoked recipient from a stale read.
        try:
            self._conn.execute("BEGIN IMMEDIATE")
        except sqlite3.Error as exc:
            # Locked database: honest domain error, not raw sqlite3.
            raise ValueError(
                f"fact_store: cannot change audience: {exc}") from None
        try:
            audience = self._audience(owner_id, fact_id)
            if audience is None:
                self._conn.rollback()
                return False
            allowed, observed = audience
            if grant and recipient not in allowed:
                allowed = allowed + (recipient,)
            if not grant:
                # Twin-aware revoke, as erasure: revoking "logl"
                # while "log1" held access returned True and left
                # the visually identical recipient in place (probe
                # 2026-12-16) -- a false revocation attestation.
                # The owner's intent is that this visual person is
                # out, so every skeleton-equal spelling goes.
                # Grant stays exact + validate_people below: adding
                # a twin spelling is refused fail-closed, never
                # merged onto the existing recipient.
                key = _person_identity_key(recipient)
                allowed = tuple(
                    p for p in allowed
                    if _person_identity_key(p) != key)
            # Validate the result before UPDATE: granting past the
            # audience cap returned True and stored a tuple records()
            # then refused as unbounded, bricking the store (probe
            # 2026-12-16). Refusal rolls back; the store stays
            # readable with its previous audience.
            allowed = validate_people(allowed, "allowed_recipients")
            observed = validate_people(observed, "observed_by")
            if grant:
                # Cross-twin check, as MemoryFact on write: granting a
                # skeleton twin of the owner or of an observer returned
                # True and stored an audience records() then refused
                # forever (no delete path) -- a bricked store attested
                # as a successful grant (probe 2026-12-16). Refuse
                # before UPDATE; rollback keeps the old audience.
                # Revoke only shrinks the audience, so it stays able
                # to remove the offending spelling from a tampered row.
                _check_fact_cross(fact_id, owner_id, allowed, observed)
            changed = self._set_audience(owner_id, fact_id, allowed, observed)
            if not changed:
                self._conn.rollback()
                return False
            self._conn.commit()
            return changed
        except sqlite3.Error as exc:
            self._conn.rollback()
            raise ValueError(
                f"fact_store: cannot change audience: {exc}") from None
        except BaseException:
            self._conn.rollback()
            raise

    def grant_recipient(self, owner_id, fact_id, recipient) -> bool:
        """Owner grants one recipient; False if not the owner's fact."""
        return self._change_audience(owner_id, fact_id, recipient, True)

    def revoke_recipient(self, owner_id, fact_id, recipient) -> bool:
        """Owner revokes one recipient; the next packet drops the fact."""
        return self._change_audience(owner_id, fact_id, recipient, False)

    def records(self, owner_id) -> list:
        """CorpusRecords for the owner's agent, gate metadata intact.

        Every row is revalidated through MemoryFact: a tampered
        audience in the DB raises instead of opening the fact.
        """
        self._require_open()
        owner_id = validate_plain_id(owner_id, "owner_id")
        try:
            rows = self._conn.execute(
                "SELECT CASE WHEN length(fact_id)<=? THEN fact_id END, "
                "CASE WHEN length(text)<=? THEN text END, "
                "CASE WHEN length(allowed_recipients)<=? "
                "THEN allowed_recipients END, "
                "CASE WHEN length(observed_by)<=? THEN observed_by END "
                "FROM facts WHERE owner_id=? ORDER BY fact_id LIMIT ?",
                (_MAX_ID, _MAX_TEXT, _MAX_AUDIENCE_JSON,
                 _MAX_AUDIENCE_JSON, owner_id,
                 _MAX_RECORDS + 1)).fetchall()
        except sqlite3.Error as exc:
            # e.g. invalid UTF-8 stored text: fail closed as ValueError,
            # never a raw driver error leaking the row shape.
            raise ValueError(f"fact_store: unreadable stored row: {exc}") from None
        if len(rows) > _MAX_RECORDS:
            raise ValueError("fact_store: too many stored facts")
        records = []
        for fact_id, text, allowed_json, observed_json in rows:
            if None in (fact_id, text, allowed_json, observed_json):
                # Over a preload cap (columns are NOT NULL): the
                # oversized value never entered Python.
                raise ValueError(
                    "fact_store: stored row exceeds size caps")
            allowed = _stored_people(allowed_json, "allowed_recipients")
            observed = _stored_people(observed_json, "observed_by")
            _fact_text(text)
            fact = MemoryFact(fact_id, owner_id, text, allowed, observed)
            records.append(CorpusRecord(
                Source(fact.fact_id, fact.text, owner_scope=owner_id),
                fact.fact_id,
                allowed_recipients=fact.allowed_recipients,
                observed_by=fact.observed_by))
        return records
