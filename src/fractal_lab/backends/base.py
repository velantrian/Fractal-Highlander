"""Shared protocols for lab graph/metadata backends."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

# Mirror of core.text_utils.safe_type_name: this module is standalone
# (no core import), so the guard is copied and pinned by
# tests/test_outer_type_name_log_forging_hardening.py. A dynamic type
# may carry any string as __name__; interpolating it into an error
# mints fake log/record lines.
_SAFE_TYPE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,127}")


def safe_type_name(value: object) -> str:
    try:
        # Real-type classification: hostile __class__ must not raise
        # BaseException past this sanitiser (except Exception missed it).
        name = value.__name__ if issubclass(type(value), type) else type(value).__name__
    except Exception:
        return "object"
    if type(name) is not str or not _SAFE_TYPE_NAME.fullmatch(name):
        return "object"
    return name


class ValidationStatus(str, Enum):
    """Honest path-level status — do not promote stubs without evidence.

    ``SMOKE_TESTED`` means the lab adapter *path* has executable smoke coverage,
    not that a particular cold instance has already been exercised.
    """

    SMOKE_TESTED = "smoke_tested"
    STUB_NOT_VALIDATED = "stub_not_validated"
    NOT_CLAIMED = "not_claimed"


# Glyphs that render as blank space but are not whitespace: a name carrying
# one ("ladybug" + U+2800) mints a twin backend beside the honest one.
_BLANK_GLYPHS = frozenset("\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc\U00013441\U00013442\U0001d159")

# Format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler)
# render as nothing yet are category Mn, so they twin an identity.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))


# Spacing-mark (Mc) viramas / musical stems: they render as nothing on a
# foreign base, so "ladybug" + U+A9C0 is an invisible twin backend.
# Mirror of core.text_utils.MC_VIRAMA_GLYPHS (16): this module is
# standalone (no core import), so the set is copied in full and
# pinned by tests/test_mc_virama_outer_layers_hardening.py.
_MC_VIRAMAS = frozenset(
    "\ua953\ua9c0\u1b44\U000111c0\U00011235\U0001134d\U000116b6\U0001193d"
    "\U0001d165\U0001d16d\u1715\u1734\u1baa\u1bf2\u1bf3\U00011f41"
)


def _is_invisible(ch: str) -> bool:
    return (
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch) in ("Co", "Cn", "Cf", "Me")
        or "\ufe00" <= ch <= "\ufe0f"
        or "\U000e0100" <= ch <= "\U000e01ef"
    )


def _has_visible_base(value: str) -> bool:
    # Letter/number/other-symbol only: bare "$"/"€" (Sc), "+" (Sm) or
    # "..." is not a backend identity; "$100", "☀", café, Велан and the
    # visible Mc vowel sign in "का" stay legal.
    return any(
        ch not in _BLANK_GLYPHS
        and ch not in _MC_VIRAMAS
        and (unicodedata.category(ch) == "So" or unicodedata.category(ch)[0] in "LN")
        for ch in value
    )


def _clean_field(value: object, *, name: str, cap: int, allow_empty: bool = False, prose: bool = False) -> str:
    """Exact-type, bounded, visibly-spelled text or refusal.

    BackendInfo is the attestation surface for replaceable tools: a plain
    string status equal to ``"smoke_tested"``, an invisible-only name, or a
    str subclass with a lying ``__eq__`` must not attest a validated backend
    that was never exercised.
    """
    if type(value) is not str:
        raise ValueError(f"backend {name} must be a plain string")
    if len(value) > cap:
        raise ValueError(f"backend {name} exceeds {cap} characters")
    if value != value.strip() or "  " in value:
        raise ValueError(f"backend {name} must not carry padding")
    def _bad(ch: str) -> bool:
        if unicodedata.category(ch) == "Cc" or ch in _BLANK_GLYPHS:
            return True
        if unicodedata.category(ch) in ("Co", "Cn"):
            return True
        if prose:  # emoji joiners/selectors are visible prose, bidi/twins are not
            return (
                ch in "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
                or ch in _MC_VIRAMAS
                or ch in _FORMAT_MN
                or unicodedata.category(ch) == "Me"
            )
        # Non-ASCII Zs is a blank twin of the space in a name/role:
        # U+1680 OGHAM SPACE MARK survives NFKC (the other Zs fold to
        # " " and already fail the NFKC check below), so
        # "graph\u1680store" attested a second backend role rendering
        # as "graph store" (probed 2026-12-17). Prose notes keep it:
        # Ogham text is legitimate there, identity fields are not prose.
        return _is_invisible(ch) or (
            ch != " " and unicodedata.category(ch) == "Zs")

    if any(_bad(ch) for ch in value):
        raise ValueError(f"backend {name} must not contain invisible characters")
    if unicodedata.normalize("NFKC", value) != value:
        raise ValueError(f"backend {name} must be NFKC-stable (no twin spelling)")
    if not allow_empty and not _has_visible_base(value):
        raise ValueError(f"backend {name} must contain visible text")
    return value


# Visual-twin identity for lab surfaces (person names, ledger labels,
# backend names). Standalone mirror of the common Cyrillic/Greek
# skeleton in core/access_gate.py (this package must not import core:
# databases are replaceable tools, not the foundation). Rare-script
# pure respellings (Coptic/Cherokee whole-token) are NOT folded here;
# the mixed-token guard below refuses them beside Latin letters, and
# that residual is documented, not hidden. S/5, Z/2, B/8, rn/m, cl/d
# stay distinct (standing judgement).
_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h", "ӏ": "l",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_SKELETON_UPPER = str.maketrans({
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J", "Ӏ": "I",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def skeleton_key(value: str) -> str:
    """Fold visual twins to one identity key (dedupe/tombstone only;
    stored spellings stay verbatim). Upper table runs before casefold
    so capital twins fold even when their lowercase partner is not a
    look-alike (В/B, Η/H)."""
    return (value.translate(_SKELETON_UPPER).casefold()
            .translate(_SKELETON).translate(_SAME_SCRIPT))


_LOOKALIKE_SCRIPTS = frozenset({
    "CYRILLIC", "GREEK", "ARMENIAN", "CHEROKEE", "COPTIC", "GEORGIAN",
    "LISU", "OSAGE", "DESERET", "RUNIC", "TIFINAGH", "WARANG",
    "CANADIAN", "VAI", "BAMUM", "MIAO",
})


def has_mixed_latin_token(value: str) -> bool:
    """True if one letter-run mixes ASCII letters with non-Latin letters.

    "Αda" (Greek Alpha), "lаdybug" (Cyrillic а), "sqlιte" and "οk"
    render as the honest Latin identity while minting a parallel one.
    Latin-extended letters (café, Łukasz, naïve) stay legal, pure
    non-Latin tokens (Велан, Αλέξανδρος) stay legal, separate tokens
    may use different scripts ("Ada Велан"), and non-lookalike
    scripts beside Latin (Egyptian sign, CJK) stay legal: only
    scripts with attested Latin look-alikes (the core registry's
    script families) plus small-capital/turned/modifier twins refuse.
    """
    token: list[str] = []

    def _mixed(chars: list[str]) -> bool:
        if not any(ch.isascii() and ch.isalpha() for ch in chars):
            return False
        def _lookalike(ch: str) -> bool:
            if ch.isascii():
                return False
            name = unicodedata.name(ch, "")
            return (
                name.split(" ", 1)[0] in _LOOKALIKE_SCRIPTS
                or "SMALL CAPITAL" in name
                or "TURNED" in name
                or name.startswith("MODIFIER LETTER")
            )

        return any(_lookalike(ch) for ch in chars)

    for ch in value:
        if unicodedata.category(ch).startswith("L"):
            token.append(ch)
        else:
            if _mixed(token):
                return True
            token = []
    return _mixed(token)


# Canonical names whose lab adapter path actually has executable smoke
# coverage (ladybug_adapter / sqlite_meta, exercised by make test-lab).
# SMOKE_TESTED is an evidence claim, not a label any caller may mint:
# the duckdb/kuzu/postgres stubs, twin spellings ("1adybug", "SQLite")
# and unknown backends must not attest it (probed 2026-12-16: 14 false
# claims accepted). Promoting a backend means adding its canonical name
# here together with the smoke tests that prove it. Weaker statuses
# (STUB_NOT_VALIDATED / NOT_CLAIMED) stay open to future candidates.
_SMOKE_TESTED_BACKENDS = frozenset({"ladybug", "sqlite"})


@dataclass(frozen=True)
class BackendInfo:
    name: str
    role: str
    status: ValidationStatus
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _clean_field(self.name, name="name", cap=64))
        if has_mixed_latin_token(self.name):
            # "lаdybug"/"Ιadybug" would attest a smoke-tested backend
            # beside the honest "ladybug" (probed 2026-12-16).
            raise ValueError("backend name must not mix Latin and non-Latin letters in one token")
        object.__setattr__(self, "role", _clean_field(self.role, name="role", cap=200))
        if type(self.status) is not ValidationStatus:
            raise ValueError(
                "backend status must be a ValidationStatus, not a look-alike string"
            )
        if (
            self.status is ValidationStatus.SMOKE_TESTED
            and self.name not in _SMOKE_TESTED_BACKENDS
        ):
            raise ValueError(
                "backend status smoke_tested requires a canonical backend "
                "with executable smoke coverage"
            )
        object.__setattr__(
            self, "notes", _clean_field(self.notes, name="notes", cap=500, allow_empty=True, prose=True)
        )

    def __reduce__(self):
        # Reconstruction goes through __init__/__post_init__, so a forged
        # pickle state (status as plain "smoke_tested" string, stub name
        # promoted) is revalidated instead of bypassing attestation.
        return (BackendInfo, (self.name, self.role, self.status, self.notes))

    def __setstate__(self, state: object) -> None:
        # A hand-built pickle can skip __reduce__ and inject __dict__
        # state directly; validate it as a fresh attestation first.
        if type(state) is not dict or set(state) != {"name", "role", "status", "notes"}:
            raise ValueError("backend info state must carry exactly its four fields")
        checked = BackendInfo(
            name=state["name"], role=state["role"],
            status=state["status"], notes=state["notes"],
        )
        for field in ("name", "role", "status", "notes"):
            object.__setattr__(self, field, getattr(checked, field))


@runtime_checkable
class GraphBackend(Protocol):
    """Minimal graph surface used by lab smoke tests."""

    def info(self) -> BackendInfo: ...

    def connect(self) -> None: ...

    def close(self) -> None: ...

    def execute(self, query: str, parameters: dict[str, Any] | None = None) -> Any: ...
