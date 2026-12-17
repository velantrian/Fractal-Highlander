"""Typed entities extracted into the semantic graph.

These schemas are the boundary between model extraction output and graph
memory: an empty name, a duplicated component or an invented status must
not become a graph fact. Lists are cleaned (strip, drop empties, dedupe
first-wins) instead of multiplying one mention into several edges —
repeat is not evidence. Unknown extra fields are refused so a renamed
extraction field fails loudly instead of being silently dropped.
"""

import inspect
import unicodedata
from datetime import date, datetime, timedelta, timezone
from itertools import islice
from zoneinfo import ZoneInfo as _ZoneInfo
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from core.text_utils import has_mixed_confusable_scripts
from core.text_utils import IDENTITY_RARE_GLYPH_SKELETON
from core.text_utils import MC_VIRAMA_GLYPHS

MAX_LIST_ITEMS = 200
MAX_ITEM_CHARS = 500
# Raw cap before any cleaning: the longest field is summary_text (20000),
# so a multi-megabyte padding/invisible shell around a short value is
# refused instead of being NFKC-scanned whole. Small honest padding and
# invisible-char cleanup inside the cap still work.
MAX_RAW_CHARS = 25000
# Confusable-script mixing is judged by the central registry in
# text_utils (has_mixed_confusable_scripts): a local six-script list
# here let Coptic/Lisu/Osage/IPA look-alikes mint twin owners beside
# the honest spelling while every id guard already refused them.
# Blank glyphs carry visible categories (U+2800 So, U+3164 Lo) yet render
# as nothing; Mc viramas render as nothing after a base letter. Either
# mints an invisible twin the category checks alone attest.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
# Egyptian full/half blank (Lo) / musical null notehead (So) and
# invisible Mn modifiers (Mongolian FVS, Egyptian mirror/damaged,
# Khitan filler) render as nothing too (probed 2026-12-16).
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _real_isinstance(value, types):
    """Classify by real type, never the instance __class__ attribute.

    isinstance() consults a hostile __class__ property: one raising
    KeyboardInterrupt/SystemExit/custom BaseException escaped entity
    validation verbatim with its message, and a __class__=str/list
    spoof crashed raw TypeError in the base-class reads below
    (2026-12-17 probe, 56/84 holes). Real subclasses still pass and
    are read through the base class as before; spoofs attest nothing.
    """
    return issubclass(type(value), types)


def _plain(value, cap=MAX_RAW_CHARS):
    """Rebuild a str without subclass hooks (lying strip/lower/len).

    Length is read through the base class first, so an oversized value
    is refused before any copy or scan is made.
    """
    if str.__len__(value) > cap:
        raise ValueError("text exceeds raw length limit")
    if type(value) is str:
        return value
    return str.__getitem__(value, slice(None))


class _FrozenList(list):
    """Validated list that cannot grow forged items after validation.

    Equality/iteration/JSON behave as a plain list; every mutator is
    refused so a validated entity cannot be quietly re-attested with
    items that never passed the identity/bounds checks.
    """

    def _frozen(self, *args, **kwargs):
        raise TypeError("validated entity lists are frozen")

    append = extend = insert = remove = pop = clear = sort = reverse = _frozen
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _frozen

    def __copy__(self):
        return _FrozenList(list.__iter__(self))

    def __deepcopy__(self, memo):
        from copy import deepcopy

        return _FrozenList(deepcopy(list(self), memo))

    def __reduce__(self):
        return (_FrozenList, (list(self),))


def _check_raw_items(raw):
    """Refuse bytes / oversized raw shells in any list-field container.

    The same items must pass the same gate whatever container carries
    them: list/tuple items were capped here, but set/frozenset and
    generator items skipped the check, so a 200K padding shell (or a
    bytes spelling pydantic decodes later) attested through those
    containers while the list spelling was refused (2026-12-17 probe).
    """
    for item in raw:
        if _real_isinstance(item, (bytes, bytearray)):
            raise ValueError("bytes are not extracted text")
        if _real_isinstance(item, str):
            _plain(item, cap=4096)


def _clean_text(value):
    """Strip invisible identity-forging characters from extracted strings.

    Zero-width/bidi format chars (Cf), lone surrogates (Cs, unencodable)
    and Cc controls other than tab/newline must not mint a visually
    identical twin entity or crash downstream UTF-8 encoding. NFKC folds
    compatibility forms so dedupe sees one mention, not two.
    """
    if _real_isinstance(value, (list, tuple)):
        # List items are whitespace-stripped by pydantic before the
        # list cleaner runs, so cap raw item shells here, before that
        # scan; the container itself is read through the base class.
        raw = (list if _real_isinstance(value, list) else tuple).__getitem__(
            value, slice(None)
        )
        if len(raw) > MAX_LIST_ITEMS:
            raise ValueError(f"at most {MAX_LIST_ITEMS} items allowed")
        _check_raw_items(raw)
        return value
    if _real_isinstance(value, (set, frozenset)):
        # Read through the base class so a subclass cannot hide its
        # stored items behind a lying __len__/__iter__.
        base = set if _real_isinstance(value, set) else frozenset
        if base.__len__(value) > MAX_LIST_ITEMS:
            raise ValueError(f"at most {MAX_LIST_ITEMS} items allowed")
        raw = list(base.__iter__(value))
        _check_raw_items(raw)
        return raw
    # Known scalars/containers return before any iterator probe: the
    # old hasattr(value, "__next__") invoked hostile instance and
    # metaclass properties on every field (raw exceptions with leaked
    # messages, a str subclass consumed per character). Static lookup
    # on the type invokes no hooks; both dunders must be callable.
    if _real_isinstance(value, (bytes, bytearray)):
        # Pydantic decodes bytes to str AFTER this before-validator, so
        # a bytes spelling bypassed every invisible-twin/NFKC/raw-cap
        # check the str spelling passes ("own\u200ber".encode()
        # attested a twin name; 5MB of spaces attested "A").
        # Extraction output is JSON text: bytes are not text here.
        raise ValueError("bytes are not extracted text")
    if value is None or _real_isinstance(
        value, (bool, int, float, complex, datetime, date, dict)
    ):
        return value
    if not _real_isinstance(value, str):
        iter_attr = inspect.getattr_static(type(value), "__iter__", None)
        next_attr = inspect.getattr_static(type(value), "__next__", None)
        if callable(iter_attr) or callable(next_attr):
            # Pydantic consumes any iterable for a list field whole
            # before _clean_list's cap runs: an endless generator hung
            # validation and a huge one was materialised in full.
            # Materialise at most cap+1 items so refusal is bounded.
            try:
                bounded = list(islice(iter(value), MAX_LIST_ITEMS + 1))
            except BaseException:
                # Caller code (hostile __iter__/__next__) raising
                # KeyboardInterrupt/SystemExit/custom BaseException
                # escaped verbatim with its message past except
                # Exception (2026-12-17 probe); sync surface, no
                # await point, so no genuine cancellation is swallowed.
                raise ValueError("iterable field could not be read") from None
            if len(bounded) > MAX_LIST_ITEMS:
                raise ValueError(f"at most {MAX_LIST_ITEMS} items allowed")
            _check_raw_items(bounded)
            return bounded
        return value
    if not _real_isinstance(value, str):
        return value
    cleaned = unicodedata.normalize("NFKC", _plain(value))
    # Zl/Zp are line/paragraph separators: fold to a plain newline so text
    # fields keep their break and identity fields can refuse it below.
    cleaned = cleaned.replace("\u2028", "\n").replace("\u2029", "\n")
    return "".join(
        ch for ch in cleaned
        if unicodedata.category(ch) not in {"Cf", "Cs"}
        and (unicodedata.category(ch) != "Cc" or ch in "\t\n\r")
    )


def _identity(value):
    """Refuse forged identity strings: names, owners, makers, group ids.

    Identity fields are single-line: a newline/tab inside a name mints a
    second log line or a look-alike twin, and Cyrillic/Latin mixed inside
    one word ("ownеr" with Cyrillic е) is a homoglyph twin of the plain
    spelling. Bilingual names across separate words stay legal, as does
    multiline prose in description/rationale/summary fields, which never
    pass through here.
    """
    if not _real_isinstance(value, str) or not value:
        return value
    value = _plain(value)
    if any(unicodedata.category(ch) == "Cc" for ch in value):
        raise ValueError("identity field must be a single line without controls")
    # Variation selectors and enclosing marks render invisibly or as a
    # decoration on the previous letter: "a" + VS16 is a twin of "a".
    # Private-use (Co) and unassigned (Cn) codepoints, braille/object-
    # replacement blanks, Hangul/Khmer fillers and the combining
    # grapheme joiner are the same trick with other categories:
    # "owner" + U+E000 minted a second, visually identical owner and
    # list dedupe kept both twins as separate edges.
    if any(
        unicodedata.category(ch) in {"Me", "Co", "Cn"}
        or ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or "\ufe00" <= ch <= "\ufe0f"
        or "\U000e0100" <= ch <= "\U000e01ef"
        for ch in value
    ):
        raise ValueError("identity field contains invisible twin characters")
    # A name of only combining marks/punctuation/currency/math symbols
    # is extraction garbage with no visible identity, as the prose side
    # already held; honest names carry a letter, digit or other-symbol
    # (an emoji project name and "$100" stay legal).
    if not any(
        (unicodedata.category(ch)[0] in "LN"
         or unicodedata.category(ch) == "So")
        and ch not in _BLANK_GLYPHS
        and ch not in _FORMAT_MN
        for ch in value
    ):
        raise ValueError("identity field has no visible identity")
    for token in value.split():
        if has_mixed_confusable_scripts(token):
            raise ValueError("identity field mixes look-alike scripts in one word")
    return value


def _prose(value):
    """Refuse phantom prose: description/rationale/summary/focus fields.

    Identity fields already demand a visible base, but prose attested
    "...", a braille blank or combining marks alone as a description,
    decision or summary the reader cannot inspect — and a blank/Co/Cn/
    Mc-virama inside real prose minted an invisible twin of the honest
    text. Emoji (So, incl. VS16 presentation) and keycaps stay legal.
    """
    if not _real_isinstance(value, str) or not value:
        return value
    value = _plain(value)
    if any(
        unicodedata.category(ch) in {"Co", "Cn"}
        or ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        for ch in value
    ):
        raise ValueError("prose field contains invisible twin characters")
    if not any(
        (unicodedata.category(ch)[0] in "LN"
         or unicodedata.category(ch) == "So")
        and ch not in _BLANK_GLYPHS
        and ch not in _FORMAT_MN
        for ch in value
    ):
        raise ValueError("prose field has no visible content")
    return value


# Visual-twin identity for list dedupe only (stored item verbatim,
# first wins, as case twins already did): components ["l1", "I1"],
# ["O0", "00"], ["ace", Cyrillic "асе"] or related ["Ox", Cyrillic
# "Ох"] attested two visually identical components/members/concepts
# as two graph edges, because the within-item mixed-script check in
# _identity cannot see across items and the dedupe key was casefold
# alone (2026-12-16 probe). Same registries as core/observer.py and
# core/access_gate.py: cross-script homoglyphs, then same-script
# l/I/1 and O/0; S/5, Z/2, B/8 and multi-glyph rn/m, cl/d stay
# distinct. A single twin-shaped item alone stays valid.
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _list_identity_key(item: str) -> str:
    return item.translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _clean_list(values: List[str]) -> List[str]:
    # Read the container through the base class: a list subclass with a
    # lying __len__/__iter__ must not forge or hide items.
    if _real_isinstance(values, list):
        raw = list.__getitem__(values, slice(None))
    elif _real_isinstance(values, tuple):
        raw = list(tuple.__getitem__(values, slice(None)))
    else:
        raise ValueError("list field must be a list")
    if len(raw) > MAX_LIST_ITEMS:
        raise ValueError(f"at most {MAX_LIST_ITEMS} items allowed")
    cleaned: List[str] = []
    seen = set()
    for value in raw:
        if not _real_isinstance(value, str):
            raise ValueError("list items must be strings")
        item = _identity(_clean_text(value).strip())
        if not item:
            continue
        if len(item) > MAX_ITEM_CHARS:
            raise ValueError(f"item exceeds {MAX_ITEM_CHARS} characters")
        # Case twins are one mention, not two edges: "Owner"/"owner" and
        # "Straße"/"STRASSE" dedupe first-wins like exact repeats, and
        # so do visual twins ("l1"/"I1", Latin/Cyrillic "ace") via the
        # skeleton key above.
        key = _list_identity_key(item)
        if key not in seen:
            seen.add(key)
            cleaned.append(item)
    return _FrozenList(cleaned)


def _aware(value: datetime) -> datetime:
    # A naive timestamp is read as UTC rather than silently shifting the
    # decision/summary in time when it is compared with aware graph dates.
    # Rebuild a plain datetime through base-class descriptors: a subclass
    # with a lying tzinfo property must not attest a naive value as
    # aware, and a tzinfo whose utcoffset raises or leaves +-24h must
    # fail here, not downstream at isoformat/comparison time.
    fields = {
        name: (date if name in ("year", "month", "day") else datetime)
        .__dict__[name].__get__(value)
        for name in ("year", "month", "day", "hour", "minute", "second",
                     "microsecond", "fold")
    }
    tzinfo = datetime.__dict__["tzinfo"].__get__(value)
    if tzinfo is None:
        return datetime(**fields, tzinfo=timezone.utc)
    plain = datetime(**fields, tzinfo=tzinfo)
    try:
        offset = tzinfo.utcoffset(plain)
    except BaseException:
        # Same mirror as core/datetime_utils: a hostile tzinfo raising
        # KeyboardInterrupt/SystemExit/custom BaseException escaped
        # verbatim with its message (2026-12-17 probe).
        raise ValueError("timestamp timezone is not usable") from None
    if offset is None:
        return datetime(**fields, tzinfo=timezone.utc)
    if not _real_isinstance(offset, timedelta):
        raise ValueError("timestamp timezone offset is out of range")
    # Rebuild a plain timedelta from base-class fields: a subclass can
    # lie in comparisons, and the validated entity must not retain a
    # hostile tzinfo carrier whose later utcoffset()/tzname()/dst()
    # flips the attested moment or raises raw downstream. Exact
    # timezone/ZoneInfo keep their name/DST semantics; every other
    # tzinfo is frozen at the offset validated here.
    fixed = timedelta(
        days=timedelta.__dict__["days"].__get__(offset),
        seconds=timedelta.__dict__["seconds"].__get__(offset),
        microseconds=timedelta.__dict__["microseconds"].__get__(offset),
    )
    if not (timedelta(hours=-24) < fixed < timedelta(hours=24)):
        raise ValueError("timestamp timezone offset is out of range")
    # Exact types only: a dynamic type named ZoneInfo with
    # __module__="zoneinfo" attested itself past the freeze and flipped
    # its offset after validation (probed 2026-12-16).
    if type(tzinfo) is timezone or type(tzinfo) is _ZoneInfo:
        return plain
    return datetime(**fields, tzinfo=timezone(fixed))


def _canonical(value, known):
    if _real_isinstance(value, str):
        # Plain copy first: this before-validator runs before the string
        # cleaner, so a subclass with lying strip()/lower() could forge
        # e.g. an Archived project into Production.
        plain = _plain(value, cap=256)
        for option in known:
            if plain.strip().lower() == option.lower():
                return option
        return plain
    return value


class _Entity(BaseModel):
    # Frozen: a validated entity is an attestation; post-validation
    # assignment must not swap in a forged name/status/priority that
    # never passed the checks above.
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, frozen=True,
        # Defaults must pass the same cleaners: without this, default
        # lists stayed plain mutable lists (append forged components
        # after validation, shared through model_copy).
        validate_default=True,
    )

    _clean_strings = field_validator("*", mode="before")(
        classmethod(lambda cls, value: _clean_text(value))
    )

    def model_copy(self, *, update=None, deep=False):
        # model_copy(update=...) bypasses validation entirely: it
        # attested name="", priority=99, owner="\u200b". An updated
        # copy is a new attestation and must revalidate; a plain copy
        # deep-copies so list fields are never shared state.
        if update:
            merged = {**self.model_dump(), **update}
            return type(self).model_validate(merged)
        return super().model_copy(deep=True)


class ProjectEntity(_Entity):
    """Project metadata extracted into the semantic graph."""

    name: str = Field(min_length=1, max_length=500, description="Название проекта")
    status: Literal["Concept", "Development", "Testing", "Production", "Archived"] = Field(
        default="Development",
        description="Статус: Concept, Development, Testing, Production, Archived",
    )
    components: List[str] = Field(default_factory=list, description="Список компонентов проекта")
    owner: str = Field(default="Unknown", max_length=500, description="Владелец/lead проекта")
    priority: int = Field(
        default=3,
        strict=True,
        ge=1,
        le=4,
        description="Приоритет: 1-Critical, 2-High, 3-Medium, 4-Low",
    )

    _clean_components = field_validator("components")(_clean_list)
    _identity_fields = field_validator("name", "owner")(
        classmethod(lambda cls, value: _identity(value))
    )

    @field_validator("status", mode="before")
    @classmethod
    def _canonical_status(cls, value):
        return _canonical(
            value, ("Concept", "Development", "Testing", "Production", "Archived")
        )

    @field_validator("owner")
    @classmethod
    def _owner_or_unknown(cls, value: str) -> str:
        return value or "Unknown"


class TechnicalConceptEntity(_Entity):
    """Technical concept or architecture pattern."""

    name: str = Field(min_length=1, max_length=500, description="Название концепции")
    description: str = Field(min_length=1, max_length=5000, description="Краткое описание концепции")
    abstraction_level: int = Field(
        default=2,
        strict=True,
        ge=1,
        le=4,
        description="Уровень: 1-Basic, 2-Intermediate, 3-Advanced, 4-Research",
    )
    related_concepts: List[str] = Field(default_factory=list)
    # Documented enum (docs/Day_2_Custom_Entities.md): an invented
    # implementation status must not become a graph fact.
    implementation_status: Literal["Theoretical", "Prototype", "Production-Ready"] = Field(
        default="Theoretical",
        description="Статус реализации: Theoretical, Prototype, Production-Ready",
    )

    _clean_related = field_validator("related_concepts")(_clean_list)
    _identity_name = field_validator("name")(
        classmethod(lambda cls, value: _identity(value))
    )
    _prose_description = field_validator("description")(
        classmethod(lambda cls, value: _prose(value))
    )

    @field_validator("implementation_status", mode="before")
    @classmethod
    def _canonical_impl(cls, value):
        return _canonical(value, ("Theoretical", "Prototype", "Production-Ready"))


class DecisionEntity(_Entity):
    """Decision that can later be superseded or reviewed."""

    decision_text: str = Field(min_length=1, max_length=5000, description="Формулировка решения")
    decision_date: datetime = Field(description="Когда принято решение")
    decision_maker: str = Field(min_length=1, max_length=500, description="Кто принял решение")
    rationale: str = Field(min_length=1, max_length=5000, description="Почему принято решение")
    # Documented enum (docs/Day_2_Custom_Entities.md).
    status: Literal["Active", "Superseded", "Rejected", "Pending-Review"] = Field(
        default="Active",
        description="Статус: Active, Superseded, Rejected, Pending-Review",
    )
    dependencies: List[str] = Field(default_factory=list)

    _clean_dependencies = field_validator("dependencies")(_clean_list)
    _aware_date = field_validator("decision_date")(_aware)
    _identity_maker = field_validator("decision_maker")(
        classmethod(lambda cls, value: _identity(value))
    )
    _prose_fields = field_validator("decision_text", "rationale")(
        classmethod(lambda cls, value: _prose(value))
    )

    @field_validator("status", mode="before")
    @classmethod
    def _canonical_decision_status(cls, value):
        return _canonical(
            value, ("Active", "Superseded", "Rejected", "Pending-Review")
        )


class TeamEntity(_Entity):
    team_name: str = Field(min_length=1, max_length=500)
    members: List[str]
    focus: str = Field(min_length=1, max_length=2000)
    communication_tool: Optional[str] = Field(default=None, max_length=200)

    _identity_team = field_validator("team_name")(
        classmethod(lambda cls, value: _identity(value))
    )
    _prose_focus = field_validator("focus")(
        classmethod(lambda cls, value: _prose(value))
    )

    @field_validator("members")
    @classmethod
    def _members_nonempty(cls, values: List[str]) -> List[str]:
        cleaned = _clean_list(values)
        if not cleaned:
            raise ValueError("a team needs at least one member")
        return cleaned

    @field_validator("communication_tool")
    @classmethod
    def _tool_or_none(cls, value: Optional[str]) -> Optional[str]:
        return _identity(value) or None


class L3Summary(_Entity):
    """Legacy-compatible typed representation of an L3 synthesis artifact."""

    summary_text: str = Field(min_length=1, max_length=20000)
    consolidated_from: List[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    group_id: str = Field(min_length=1, max_length=500)

    _clean_sources = field_validator("consolidated_from")(_clean_list)
    _aware_generated = field_validator("generated_at")(_aware)
    _identity_group = field_validator("group_id")(
        classmethod(lambda cls, value: _identity(value))
    )
    _prose_summary = field_validator("summary_text")(
        classmethod(lambda cls, value: _prose(value))
    )
