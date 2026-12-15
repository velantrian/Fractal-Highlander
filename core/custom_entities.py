"""Typed entities extracted into the semantic graph.

These schemas are the boundary between model extraction output and graph
memory: an empty name, a duplicated component or an invented status must
not become a graph fact. Lists are cleaned (strip, drop empties, dedupe
first-wins) instead of multiplying one mention into several edges —
repeat is not evidence. Unknown extra fields are refused so a renamed
extraction field fails loudly instead of being silently dropped.
"""

import unicodedata
from datetime import date, datetime, timedelta, timezone
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_LIST_ITEMS = 200
MAX_ITEM_CHARS = 500
# Raw cap before any cleaning: the longest field is summary_text (20000),
# so a multi-megabyte padding/invisible shell around a short value is
# refused instead of being NFKC-scanned whole. Small honest padding and
# invisible-char cleanup inside the cap still work.
MAX_RAW_CHARS = 25000
# Scripts whose letters contain Latin/Cyrillic look-alikes. Mixing any two
# in one identity word can mint a visually identical twin (Greek omicron
# for o, Armenian for a, Cherokee for Latin capitals); pure single-script
# words and bilingual names across separate words stay legal.
_CONFUSABLE_SCRIPTS = (
    "LATIN", "CYRILLIC", "GREEK", "ARMENIAN", "GEORGIAN", "CHEROKEE",
)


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


def _clean_text(value):
    """Strip invisible identity-forging characters from extracted strings.

    Zero-width/bidi format chars (Cf), lone surrogates (Cs, unencodable)
    and Cc controls other than tab/newline must not mint a visually
    identical twin entity or crash downstream UTF-8 encoding. NFKC folds
    compatibility forms so dedupe sees one mention, not two.
    """
    if isinstance(value, (list, tuple)):
        # List items are whitespace-stripped by pydantic before the
        # list cleaner runs, so cap raw item shells here, before that
        # scan; the container itself is read through the base class.
        raw = (list if isinstance(value, list) else tuple).__getitem__(
            value, slice(None)
        )
        if len(raw) > MAX_LIST_ITEMS:
            raise ValueError(f"at most {MAX_LIST_ITEMS} items allowed")
        for item in raw:
            if isinstance(item, str):
                _plain(item, cap=4096)
        return value
    if not isinstance(value, str):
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
    if not isinstance(value, str) or not value:
        return value
    value = _plain(value)
    if any(unicodedata.category(ch) == "Cc" for ch in value):
        raise ValueError("identity field must be a single line without controls")
    # Variation selectors and enclosing marks render invisibly or as a
    # decoration on the previous letter: "a" + VS16 is a twin of "a".
    if any(
        unicodedata.category(ch) == "Me"
        or "\ufe00" <= ch <= "\ufe0f"
        or "\U000e0100" <= ch <= "\U000e01ef"
        for ch in value
    ):
        raise ValueError("identity field contains invisible twin characters")
    for token in value.split():
        scripts = {
            script
            for ch in token
            for script in _CONFUSABLE_SCRIPTS
            if script in unicodedata.name(ch, "")
        }
        if len(scripts) > 1:
            raise ValueError("identity field mixes look-alike scripts in one word")
    return value


def _clean_list(values: List[str]) -> List[str]:
    # Read the container through the base class: a list subclass with a
    # lying __len__/__iter__ must not forge or hide items.
    if isinstance(values, list):
        raw = list.__getitem__(values, slice(None))
    elif isinstance(values, tuple):
        raw = list(tuple.__getitem__(values, slice(None)))
    else:
        raise ValueError("list field must be a list")
    if len(raw) > MAX_LIST_ITEMS:
        raise ValueError(f"at most {MAX_LIST_ITEMS} items allowed")
    cleaned: List[str] = []
    seen = set()
    for value in raw:
        if not isinstance(value, str):
            raise ValueError("list items must be strings")
        item = _identity(_clean_text(value).strip())
        if not item:
            continue
        if len(item) > MAX_ITEM_CHARS:
            raise ValueError(f"item exceeds {MAX_ITEM_CHARS} characters")
        # Case twins are one mention, not two edges: "Owner"/"owner" and
        # "Straße"/"STRASSE" dedupe first-wins like exact repeats.
        key = item.casefold()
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
    except Exception:
        raise ValueError("timestamp timezone is not usable") from None
    if offset is None:
        return datetime(**fields, tzinfo=timezone.utc)
    if not isinstance(offset, timedelta) or not (
        timedelta(hours=-24) < offset < timedelta(hours=24)
    ):
        raise ValueError("timestamp timezone offset is out of range")
    return plain


def _canonical(value, known):
    if isinstance(value, str):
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
        extra="forbid", str_strip_whitespace=True, frozen=True
    )

    _clean_strings = field_validator("*", mode="before")(
        classmethod(lambda cls, value: _clean_text(value))
    )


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
