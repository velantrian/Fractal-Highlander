"""LadybugDB adapter — primary runnable lab path (smoke-tested, not Graphiti parity)."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Callable, TypeVar

import ladybug as lb

from fractal_lab.backends.base import (
    BackendInfo, ValidationStatus, has_mixed_latin_token, safe_type_name,
    skeleton_key,
)

T = TypeVar("T")

MAX_PERSON_NAME_CHARS = 200
MAX_PERSON_AGE = 10_000


class TombstonedNodeError(PermissionError):
    """A guarded create was refused because the name was erased earlier.

    The tombstone lives in the database file itself (``LabTombstone``), so it
    survives reopening the same file, including through a symlink/hardlink.
    Raw ``execute()`` is read-only, so it cannot resurrect an erased node;
    only the explicitly named ``unsafe_execute()`` bypasses that gate.
    Identity is the stripped, skeleton-folded name: erasing ``Ada`` also blocks
    recreating ``ada`` or ``" Ada "``.
    """


class UnsafeRawWriteError(PermissionError):
    """Raw ``execute()`` refused a write/DDL/transaction-control statement.

    ``execute()`` is the read-only path. Guarded writes go through
    ``create_person`` / ``erase_person``; test seeding that truly needs raw
    Cypher must say so via ``unsafe_execute()``.
    """


_WRITE_KEYWORDS = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|COPY|LOAD|EXPORT|"
    r"ATTACH|INSTALL|CALL|BEGIN|COMMIT|ROLLBACK|CHECKPOINT|VACUUM|ANALYZE|"
    r"IMPORT|TRUNCATE|UPSERT|RENAME|PRAGMA)\b",
    re.IGNORECASE,
)
_QUOTED_OR_COMMENT = re.compile(
    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`[^`]*`|//[^\n]*|/\*.*?\*/",
    re.DOTALL,
)


def _real_isinstance(value: object, types: type | tuple[type, ...]) -> bool:
    """isinstance by real type: a hostile ``__class__`` property must not
    raise (verbatim, secret included) or spoof str/dict/bool/Path here --
    a spoofed ``disposable=True`` would attest a mode nobody granted.
    Honest subclasses still pass and are read via the base class."""
    return issubclass(type(value), types)


def _raw_write_keyword(query: str) -> str | None:
    """First write keyword outside string literals/comments, else None.

    Fail-closed heuristic gate for the lab read path, not a Cypher parser:
    a keyword in a property name (``p.set``) is refused too, while the same
    word inside a quoted value or a bound parameter is data, not a write.
    Adjacent quoted literals (``'x'' CREATE ...'``) are refused as
    ``ADJACENT-LITERALS``: the driver rejects that quoting too, and treating
    the second literal as inert text would hide a keyword from this gate.
    """
    spans = [m.span() for m in _QUOTED_OR_COMMENT.finditer(query)]
    for (prev_start, prev_end), (start, _) in zip(spans, spans[1:]):
        both_quoted = query[prev_start] in "'\"`" and query[start] in "'\"`"
        if both_quoted and not query[prev_end:start].strip():
            return "ADJACENT-LITERALS"
    match = _WRITE_KEYWORDS.search(_QUOTED_OR_COMMENT.sub(" ", query))
    return match.group(1).upper() if match else None


def _is_catalog_already_exists(exc: BaseException) -> bool:
    """Ladybug raises RuntimeError when CREATE NODE/REL TABLE hits an existing name."""
    if not _real_isinstance(exc, RuntimeError):
        return False
    return "already exists" in str(exc).lower()


def _is_missing_table(exc: BaseException) -> bool:
    if not _real_isinstance(exc, RuntimeError):
        return False
    text = str(exc).lower()
    return any(
        phrase in text
        for phrase in ("does not exist", "not exist", "cannot find", "not found")
    )


# Blank-rendering glyphs whose category looks ordinary (So/Lo/Mn), plus
# private-use (Co), noncharacter (Cn) and variation selectors: "Ada\u2800"
# renders exactly as "Ada" while minting a parallel primary key, so an
# erased identity could be resurrected under its invisible twin.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


# Mc viramas / musical stems render as nothing on a Latin base, and Me
# enclosing marks only decorate it: "Ada\ua9c0" resurrected an erased
# identity past its tombstone. Visible Mc (e.g. U+093E) stays legal.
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
            or unicodedata.category(ch) in ("Co", "Cn", "Me")
            or "\ufe00" <= ch <= "\ufe0f"
            or "\U000e0100" <= ch <= "\U000e01ef")


def _plain(value: str) -> str:
    # A str subclass can lie in strip()/len() and forge a clean identity
    # over different stored characters; rebuild from storage.
    return str.__str__(value)


def clean_person_name(name: object) -> str:
    """Validate a lab person name; return its stripped stored form.

    Names are identity here (primary key + tombstone), so non-strings are
    never coerced (``123`` must not silently become ``"123"``) and blank,
    control/format/invisible-bearing or oversized names are refused
    before any query.
    """
    if not _real_isinstance(name, str):
        raise ValueError(f"person name must be a string, got {safe_type_name(name)}")
    cleaned = _plain(name).strip()
    if not cleaned:
        raise ValueError("person name must not be empty or blank")
    if len(cleaned) > MAX_PERSON_NAME_CHARS:
        raise ValueError(f"person name exceeds {MAX_PERSON_NAME_CHARS} characters")
    if any(unicodedata.category(ch) in ("Cc", "Cf", "Cs", "Zl", "Zp")
           or (ch != " " and unicodedata.category(ch) == "Zs")
           for ch in cleaned):
        # Non-ASCII Zs (NBSP, U+1680 Ogham space, ...) renders as the
        # plain space: "Ada\u1680Lovelace" was stored beside
        # "Ada Lovelace" as a second spelling of one identity
        # (probed 2026-12-17). _identity_key already folded it for
        # tombstones; the stored form must not twin either.
        raise ValueError("person name must not contain control/format characters")
    if any(_is_invisible(ch) for ch in cleaned) or not any(
            (unicodedata.category(ch)[0] in "LN"
             or unicodedata.category(ch) == "So")
            and not _is_invisible(ch)
            for ch in cleaned):
        # Visible base is L/N/So only: "$"/"€" (Sc) attested a phantom
        # person; "$100" and "☀" stay legal.
        raise ValueError("person name must not contain invisible characters")
    if has_mixed_latin_token(cleaned):
        # Identity is the name: any non-Latin look-alike inside a Latin
        # token (Greek/Cherokee/Coptic, not only Cyrillic) would bypass
        # the tombstone of the visually identical name (probed
        # 2026-12-16: Greek/Cherokee/Coptic "Ada" twins created beside
        # the honest node). Separate tokens may use different scripts.
        raise ValueError("person name must not mix Latin and non-Latin letters in one token")
    return cleaned


def _identity_key(name: str) -> str:
    """Canonical identity for tombstone/duplicate checks (lab scale scan).

    NFKC + invisible-drop + casefold + whitespace collapse, so visually
    identical spellings share one identity: NFD ``cafe\\u0301`` vs NFC
    ``café``, fullwidth ``Ａｄａ``, NBSP/double-space variants, and legacy
    rows stored with an invisible suffix before clean_person_name refused
    them. Erasing the honest spelling therefore also deletes its twins.
    """
    # Skeleton-fold visual twins too: erasing "Al"/"Bo" must tombstone
    # "A1"/"B0" (l/1, O/0), and a legacy Greek/Cyrillic twin row must
    # die with the honest spelling. Skeleton runs before and after
    # NFKC (NFKC can both rewrite and produce twin glyphs).
    folded = unicodedata.normalize("NFKC", skeleton_key(_plain(name)))
    visible = "".join(ch for ch in folded if not _is_invisible(ch))
    return " ".join(skeleton_key(visible).split())


def _lookup_person_name(name: object) -> str:
    """Cleaned spelling for lookup/erasure surfaces.

    Writing a space-twin spelling is refused (clean_person_name), but
    asking "was this erased?" or erasing by a respelled name must
    still find the honest identity -- erasure is not evadable by
    respelling the space (NBSP/Ogham variants folded here, then the
    usual validation runs; the tombstone is stored in the folded,
    honest spelling).
    """
    if _real_isinstance(name, str) and str.__len__(name) <= MAX_PERSON_NAME_CHARS + 64:
        name = "".join(
            " " if ch != " " and unicodedata.category(ch) == "Zs" else ch
            for ch in _plain(name))
    return clean_person_name(name)


def _clean_age(age: object) -> int:
    # bool is an int subclass; float 36.9 used to round to 37 and "36" to
    # coerce silently in the driver. Age is stored data: refuse, don't guess.
    if type(age) is not int:
        raise ValueError(f"person age must be an integer, got {safe_type_name(age)}")
    if not 0 <= age <= MAX_PERSON_AGE:
        raise ValueError(f"person age must be within 0..{MAX_PERSON_AGE}")
    return age


class LadybugAdapter:
    """Thin wrapper around ladybug.Database / Connection.

    Does **not** claim graphiti_core compatibility or Neo4j parity.

    ``info().status`` is a path-level ledger claim (backed by lab smoke tests),
    not proof that this particular instance has been exercised.
    """

    def __init__(self, path: str | Path, *, disposable: bool = False) -> None:
        """``disposable=True`` is the smoke-test mode: the adapter may only
        create a new database file and refuses to open one that already exists.
        Smoke helpers that create tables or delete rows run only in that mode,
        so they can never touch a pre-existing (user) database file. Opening an
        existing Ladybug file rewrites it even for reads, hence the refusal
        happens before ``ladybug.Database`` is called. The same adapter may
        reconnect to the file it created (verified by device+inode, so a
        swapped-in foreign file is still refused).
        """
        if type(disposable) is not bool:
            raise ValueError("disposable must be a boolean")
        if _real_isinstance(path, str):
            path = _plain(path)
        if not _real_isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("database path must be a non-empty string or Path")
        if any(unicodedata.category(ch) == "Cs" for ch in str(path)):
            raise ValueError("database path must not contain lone surrogates")
        if any(_is_invisible(ch)
               or unicodedata.category(ch) == "Cc"
               or (ch != " " and unicodedata.category(ch) == "Zs")
               for ch in str(path)):
            # "graph\u2800.db" is a second database rendering as the
            # honest one; erasures/tombstones there never meet. Same
            # for "graph\u1680.db" (Ogham space, NFKC-stable), and a
            # newline in the path forges log lines (probed 2026-12-17).
            # A plain ASCII space in the path stays legal.
            raise ValueError("database path must not contain invisible characters")
        self.path = Path(path)
        self.disposable = disposable
        self._owns_file = False
        self._owned_identity: tuple[int, int] | None = None
        self._db: lb.Database | None = None
        self._conn: lb.Connection | None = None
        self._lab_schema_ready = False
        self._smoke_schema_ready = False

    def info(self) -> BackendInfo:
        return BackendInfo(
            name="ladybug",
            role="primary on-disk property graph (lab)",
            status=ValidationStatus.SMOKE_TESTED,
            notes=(
                "Path-level smoke claim only; Cypher node/rel round-trip. "
                "Graphiti parity NOT VALIDATED"
            ),
        )

    def existing_files(self) -> list[Path]:
        """The database file and its sidecars (e.g. ``<name>.wal``) on disk."""
        if not self.path.parent.exists():
            return []
        prefix = self.path.name + "."
        return sorted(
            entry for entry in self.path.parent.iterdir()
            if entry.name == self.path.name or entry.name.startswith(prefix)
        )

    def connect(self) -> None:
        if self._conn is not None:
            raise RuntimeError("LadybugAdapter is already connected; close() first")
        if self.path.is_dir():
            raise ValueError(f"database path is a directory: {self.path}")
        if self.disposable:
            if self._owns_file:
                # Reconnect only to the very file this adapter created.
                if self.path.exists():
                    stat = self.path.stat()
                    if self._owned_identity != (stat.st_dev, stat.st_ino):
                        raise FileExistsError(
                            "disposable Ladybug database file was replaced; "
                            f"refusing to open {self.path}"
                        )
            else:
                existing = self.existing_files()
                if existing:
                    raise FileExistsError(
                        "disposable Ladybug database must be a new path; refusing to open "
                        f"existing {', '.join(str(path) for path in existing)}"
                    )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = lb.Database(str(self.path))
        try:
            self._conn = lb.Connection(self._db)
        except BaseException:
            self._db = None
            raise
        self._lab_schema_ready = False
        self._smoke_schema_ready = False
        if self.disposable:
            self._owns_file = True
            if self.path.exists():
                stat = self.path.stat()
                self._owned_identity = (stat.st_dev, stat.st_ino)

    def _require_disposable(self, operation: str) -> None:
        if not (self.disposable and self._owns_file):
            raise PermissionError(
                f"{operation} only runs on a database this adapter created "
                "(LadybugAdapter(path, disposable=True)); refusing to modify "
                f"{self.path}"
            )

    def close(self) -> None:
        # Ladybug Connection/Database expose no explicit close in 0.20.3; drop refs.
        self._conn = None
        self._db = None
        self._lab_schema_ready = False
        self._smoke_schema_ready = False

    def __enter__(self) -> "LadybugAdapter":
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def conn(self) -> lb.Connection:
        if self._conn is None:
            raise RuntimeError("LadybugAdapter is not connected; call connect() first")
        return self._conn

    def _execute_raw(self, query: str, parameters: dict[str, Any] | None = None) -> Any:
        # The pinned Ladybug 0.20.3 driver binds values itself. Never interpolate
        # untrusted note/source text into Cypher, including for this lab path.
        return self.conn.execute(query, parameters=parameters)

    @staticmethod
    def _validate_query(
        query: object, parameters: object
    ) -> tuple[str, dict[str, Any] | None]:
        """Validate and return plain copies the driver will actually see.

        A str/dict subclass can lie in strip()/len()/items(), so validation
        over the caller's object could attest different text than the
        driver binds; rebuild query and parameters from storage first.
        """
        if not _real_isinstance(query, str):
            raise ValueError("query must be a non-empty string")
        plain_query = _plain(query)
        if not plain_query.strip():
            raise ValueError("query must be a non-empty string")
        if len(plain_query) > 100_000 or any(
            unicodedata.category(ch) == "Cs" for ch in plain_query
        ):
            raise ValueError("query is too long or contains lone surrogates")
        if parameters is None:
            return plain_query, None
        if not _real_isinstance(parameters, dict):
            raise ValueError("parameters must be a dict or None")
        pairs = list(dict.items(parameters))
        if len(pairs) > 1000:
            raise ValueError("too many parameters")
        plain_parameters: dict[str, Any] = {}
        for key, value in pairs:
            if not _real_isinstance(key, str):
                raise ValueError("parameter names must be clean short strings")
            plain_key = _plain(key)
            if (not plain_key.strip() or len(plain_key) > 200
                    or any(unicodedata.category(ch)
                           in ("Cc", "Cf", "Cs", "Zl", "Zp")
                           or _is_invisible(ch) for ch in plain_key)
                    or not any(unicodedata.category(ch)[0] in "LN"
                               for ch in plain_key)):
                raise ValueError("parameter names must be clean short strings")
            if plain_key in plain_parameters:
                raise ValueError("duplicate parameter name")
            if _real_isinstance(value, str):
                value = _plain(value)
                if any(unicodedata.category(ch) == "Cs" for ch in value):
                    raise ValueError(
                        "parameter values must not contain lone surrogates")
            plain_parameters[plain_key] = value
        return plain_query, plain_parameters

    def execute(self, query: str, parameters: dict[str, Any] | None = None) -> Any:
        """Read-only Cypher. Write/DDL/transaction-control keywords are
        refused before the driver sees them, so raw CREATE/MERGE/SET/DELETE
        cannot resurrect an erased node or drop its tombstone (AB/AD).
        Use ``create_person`` / ``erase_person`` for guarded lab writes.
        """
        query, parameters = self._validate_query(query, parameters)
        keyword = _raw_write_keyword(query)
        if keyword is not None:
            raise UnsafeRawWriteError(
                f"raw execute() is read-only; refusing {keyword} statement. "
                "Use create_person/erase_person, or unsafe_execute() for "
                "explicit test seeding"
            )
        return self._execute_raw(query, parameters=parameters)

    def unsafe_execute(self, query: str, parameters: dict[str, Any] | None = None) -> Any:
        """UNSAFE raw Cypher passthrough: bypasses the read-only gate and
        the tombstone guard. For test seeding/fixtures only; never for
        erasure-sensitive or user-data writes.
        """
        query, parameters = self._validate_query(query, parameters)
        return self._execute_raw(query, parameters=parameters)

    def _create_tables(self, queries: tuple[str, ...]) -> None:
        for query in queries:
            try:
                self._execute_raw(query)
            except RuntimeError as exc:
                if not _is_catalog_already_exists(exc):
                    raise

    def _ensure_lab_schema(self) -> None:
        """Create lab tables if absent (guarded API only; explicit write).

        Ensured once per connection: previously every ``is_tombstoned``
        re-ran three DDL statements (4 raw queries per check). If a table is
        dropped behind our back via ``unsafe_execute``, the guarded call
        that notices re-ensures once and retries (see ``_guarded``).
        """
        if self._lab_schema_ready:
            return
        self._create_tables((
            "CREATE NODE TABLE LabPerson(name STRING PRIMARY KEY, age INT64)",
            "CREATE REL TABLE LabKnows(FROM LabPerson TO LabPerson, since INT64)",
            "CREATE NODE TABLE LabTombstone(name STRING PRIMARY KEY)",
        ))
        self._lab_schema_ready = True
        self._smoke_schema_ready = True

    def _guarded(self, operation: Callable[[], T]) -> T:
        self._ensure_lab_schema()
        try:
            return operation()
        except RuntimeError as exc:
            if not _is_missing_table(exc):
                raise
            self._lab_schema_ready = False
            self._smoke_schema_ready = False
            self._ensure_lab_schema()
            return operation()

    def _stored_names(self, table: str) -> list[str]:
        rows = self._execute_raw(f"MATCH (n:{table}) RETURN n.name")
        return [row[0] for row in rows if _real_isinstance(row[0], str)]

    def _tombstoned_key(self, key: str) -> bool:
        return any(_identity_key(name) == key for name in self._stored_names("LabTombstone"))

    def is_tombstoned(self, name: str) -> bool:
        """True if ``name`` was erased via the guard.

        Identity is stripped + case-folded, so legacy exact-case tombstones
        and new canonical ones both match any spelling variant.
        """
        key = _identity_key(_lookup_person_name(name))
        return self._guarded(lambda: self._tombstoned_key(key))

    def create_person(self, name: str, age: int) -> None:
        """Guarded create: refuses a tombstoned or duplicate identity."""
        cleaned = clean_person_name(name)
        clean_age = _clean_age(age)
        key = _identity_key(cleaned)

        def _create() -> None:
            if self._tombstoned_key(key):
                raise TombstonedNodeError(
                    f"{cleaned!r} was erased and is tombstoned; refusing to recreate it"
                )
            if any(_identity_key(existing) == key
                   for existing in self._stored_names("LabPerson")):
                raise ValueError(f"person {cleaned!r} already exists")
            self._execute_raw(
                "CREATE (p:LabPerson {name: $name, age: $age})",
                parameters={"name": cleaned, "age": clean_age},
            )

        self._guarded(_create)

    def erase_person(self, name: str) -> None:
        """Guarded erase: tombstone first, then delete node+edges.

        Tombstone-first ordering means a crash or failure mid-erase can
        never leave an erased name recreatable: the node may briefly remain,
        but ``create_person`` already refuses it and a repeated erase
        converges. (An explicit BEGIN was rejected: attempting one inside a
        caller's transaction destroys that transaction in this driver.)
        Every spelling variant of the identity is deleted. Idempotent:
        erasing an absent or already-tombstoned name keeps a single
        tombstone and does not raise.
        """
        cleaned = _lookup_person_name(name)
        key = _identity_key(cleaned)

        def _erase() -> None:
            if not self._tombstoned_key(key):
                # Stored in the cleaned original spelling (legacy rows look
                # the same); matching is case-folded, so form is cosmetic.
                self._execute_raw(
                    "CREATE (t:LabTombstone {name: $name})",
                    parameters={"name": cleaned},
                )
            variants = [
                existing for existing in self._stored_names("LabPerson")
                if _identity_key(existing) == key
            ]
            # Ladybug rejects undirected rel DELETE; remove both directions.
            for variant in variants:
                for pattern in (
                    "MATCH (p:LabPerson {name: $name})-[r:LabKnows]->() DELETE r",
                    "MATCH (p:LabPerson {name: $name})<-[r:LabKnows]-() DELETE r",
                    "MATCH (p:LabPerson {name: $name}) DELETE p",
                ):
                    self._execute_raw(pattern, parameters={"name": variant})

        self._guarded(_erase)

    def ensure_smoke_schema(self) -> None:
        """Create Person/Knows smoke tables; ignore only catalog-already-exists."""
        self._require_disposable("ensure_smoke_schema")
        if self._smoke_schema_ready:
            return
        self._create_tables((
            "CREATE NODE TABLE LabPerson(name STRING PRIMARY KEY, age INT64)",
            "CREATE REL TABLE LabKnows(FROM LabPerson TO LabPerson, since INT64)",
        ))
        self._smoke_schema_ready = True

    def smoke_write_read(self) -> list[list[Any]]:
        """Write two nodes + one rel; return MATCH rows.

        Clears prior ``LabPerson`` / ``LabKnows`` rows first, so it runs only on
        a disposable database created by this adapter. Refuses when a smoke
        name is tombstoned: the smoke path must not resurrect an erased
        identity through raw CREATE.
        """
        self._require_disposable("smoke_write_read")
        self._ensure_lab_schema()
        for smoke_name in ("Ada", "Bob"):
            if self._tombstoned_key(_identity_key(smoke_name)):
                raise TombstonedNodeError(
                    f"smoke name {smoke_name!r} is tombstoned; refusing to recreate it"
                )
        self._execute_raw("MATCH (a:LabPerson)-[r:LabKnows]->(b:LabPerson) DELETE r")
        self._execute_raw("MATCH (p:LabPerson) DELETE p")
        self._execute_raw(
            "CREATE (a:LabPerson {name: 'Ada', age: 36}), "
            "(b:LabPerson {name: 'Bob', age: 40}), "
            "(a)-[:LabKnows {since: 2020}]->(b)"
        )
        result = self._execute_raw(
            "MATCH (a:LabPerson)-[k:LabKnows]->(b:LabPerson) "
            "RETURN a.name, b.name, k.since ORDER BY a.name"
        )
        return [list(row) for row in result]
