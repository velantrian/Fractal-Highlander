"""Highlander Agent v6 — Typed Contracts for 4 Tools, Observer Ledger, and Repair Feedback.

Design invariants:
- Static prompt prefix (system prompt + 4 tool schemas) stays byte-identical across
  SHORT <-> NORMAL switches and Repair attempts to preserve KV/prefix cache.
- Real corpus source_ids never enter LLM packets; all tool I/O uses opaque SRC-###
  and whole-sentence references SRC-###:S#.
- ObserverLedger is host-owned; contradictions and open_questions are append-only.
- Error codes align with verifier.py (HighlanderVerifier v6).

Hardening (2026-12-15): contracts are validated at construction and revalidated
at use, because frozen dataclasses can be mutated via object.__setattr__ and
plain dataclasses otherwise attest forged values (invisible/blank twins,
lying subclasses, derived-but-citable hits, SOURCE claims without refs,
ledger call-count inflation, fingerprint-blind contradiction swaps).
Malformed model tool calls raise ValueError; the agent dispatch turns that
into ERR_INVALID_JSON_SCHEMA repair feedback instead of crashing.
Foundation is memory/provenance/verifier/Observer/permission boundaries;
databases (LadybugDB, SQLite, ...) are interchangeable tools, not identity.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Optional, Protocol

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MC_VIRAMA_GLYPHS,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    fold_seen_lookalikes,
    has_identifier_dot_lookalike,
    has_non_ascii_decimal_digit,
    is_mixed_script_identifier,
    safe_type_name,
)

__all__ = [
    "ResponseMode", "Verdict", "ProvenanceStatus", "EvidenceTier", "CalcOp",
    "CanonicalUnit", "RepairAction", "ErrorCode",
    "OpaqueIdMap",
    "SearchIndexInput", "SearchHit", "SearchIndexOutput",
    "ReadSpanInput", "SentenceSpan", "ReadSpanOutput",
    "OperandRef", "RunCalcInput", "CalcTrace", "RunCalcOutput",
    "AtomicClaim", "SubmitVerdictInput", "RepairFeedback", "SubmitVerdictOutput",
    "PolicyGate", "HighlanderToolbox",
    "ContradictionEntry", "ObserverLedger",
    "REPAIR_ROUTING", "adapt_schema_for_provider",
]

# =====================================================================
# 1. Core Literal Types & Error Codes
# =====================================================================

ResponseMode = Literal["SHORT", "NORMAL"]
Verdict = Literal["CONFIRMED", "CONTRADICTED", "UNKNOWN", "PARTIAL"]
ProvenanceStatus = Literal["SOURCE", "INFERRED", "NOT_FOUND"]
EvidenceTier = Literal["primary", "derived", "model_output"]
CalcOp = Literal["sum", "diff", "ratio", "compare_le", "compare_ge", "ast_expr"]
CanonicalUnit = Literal[
    "usd", "eur", "rub", "gbp",
    "kg", "g", "mg",
    "kb", "mb", "gb", "tb",
    "ms", "token", "pct", "count", "bool", "m", "mark", "knot",
]

RepairAction = Literal[
    "READ_MISSING_SPAN",
    "FIX_QUOTE_WHOLE_SENTENCE",
    "FIX_NUM_UNIT_OR_SIGN",
    "FIX_POLARITY_OR_MODALITY",
    "RUN_CALC_ALL_OPERANDS",
    "EMIT_CONTRADICTED",
    "EMIT_UNKNOWN",
    "RETRY_COMPACT_JSON",
]

ErrorCode = Literal[
    "ERR_EMPTY_INPUT",
    "ERR_NO_ELIGIBLE_PRIMARY_SOURCE",
    "ERR_QUOTE_NOT_FOUND_IN_PRIMARY",
    "ERR_QUOTE_NOT_WHOLE_SENTENCE",
    "ERR_DATE_MISMATCH",
    "ERR_ID_MISMATCH",
    "ERR_NUM_UNIT_PAIR_MISMATCH",
    "ERR_UNIT_MISMATCH",
    "ERR_NUMBER_MISMATCH",
    "ERR_NEGATION_DROPPED",
    "ERR_NEGATION_HALLUCINATED",
    "ERR_MODALITY_DROPPED",
    "ERR_UNGROUNDED_ANSWER",
    "ERR_EMPTY_CONTENT",
    "ERR_NLI_CONTRADICTION",
    "ERR_NLI_NOT_ENTAILED",
    "ERR_CALC_OPERAND_NOT_IN_SPAN",
    "ERR_CALC_MISSING_OPERANDS",
    "ERR_CALC_UNIT_INCOMPATIBLE",
    "ERR_CALC_SYNTAX",
    "ERR_CONFLICT_UNRESOLVED",
    "ERR_MISSING_QUESTION_PART",
    "ERR_TRANSPORT_TRUNCATED",
    "ERR_INVALID_JSON_SCHEMA",
    "ERR_SHORT_LIMIT_EXCEEDED",
    "ERR_REPAIR_NO_NEW_INFO",
    "ERR_REPAIR_DUPLICATE_CANDIDATE",
    "ERR_POLICY_DENIED",
]

_MODES = frozenset(ResponseMode.__args__)
_VERDICTS = frozenset(Verdict.__args__)
_PROVENANCE = frozenset(ProvenanceStatus.__args__)
_TIERS = frozenset(EvidenceTier.__args__)
_CALC_OPS = frozenset(CalcOp.__args__)
_UNITS = frozenset(CanonicalUnit.__args__)
_ACTIONS = frozenset(RepairAction.__args__)
_ERROR_CODES = frozenset(ErrorCode.__args__)

_SRC_RE = re.compile(r"SRC-\d{3}\Z")
_REF_RE = re.compile(r"SRC-\d{3}:S[1-9]\d{0,6}\Z")
_CALC_RE = re.compile(r"CALC-\d{2,6}\Z")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}\Z")
_HASH_RE = re.compile(r"[0-9a-f]{16}\Z")
_DECIMAL_RE = re.compile(r"-?\d+(?:\.\d+)?\Z")
_DATE_RE = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})"
    r"(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d{1,6})?)?"
    r"(?:Z|([+-])(\d{2}):?(\d{2}))?)?\Z")

# Glyphs that render blank/invisible but are not Cf: braille blank, object
# replacement, Hangul/Khmer fillers. Plus Cf/Cn/Co/Cs and variation selectors.
# Egyptian full/half blank (U+13441/U+13442, Lo), musical null notehead
# (U+1D159, So), Khitan filler (U+16FE4, Mn) and Egyptian mirror/modifiers
# (U+13440, U+13447-U+13455, Mn) render as nothing too (same set as
# agent_v6/verifier): without them "velan"+blank minted a twin owner
# partition, a blank alone passed as query/sentence, and "doc-1"+blank
# minted a second opaque SRC id. Lost signs U+13443-U+13446 stay visible.
_BLANK_GLYPHS = frozenset(
    "\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013440\U00013441\U00013442\U0001d159\U00016fe4"
    "\U00013447\U00013448\U00013449\U0001344a\U0001344b\U0001344c"
    "\U0001344d\U0001344e\U0001344f\U00013450\U00013451\U00013452"
    "\U00013453\U00013454\U00013455")

# Mc-class viramas (plus musical combining stems) render as nothing after
# a foreign base, unlike visible Mc vowel signs: "doc-1"+U+A9C0 minted a
# second opaque SRC id for the same real source, and Me enclosing marks
# twinned claims/answers/queries the same way (same set as sibling passes).
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _is_invisible(ch: str) -> bool:
    o = ord(ch)
    if ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS \
            or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF:
        return True
    return unicodedata.category(ch) in ("Cf", "Cn", "Co", "Cs", "Me")


def _has_visible_base(value: str) -> bool:
    # Letter/number/other-symbol only: bare "$"/"€" (Sc) or "..." is not
    # an identity, claim or sentence; "$100", "☀", café, Велан, visible
    # Mc vowel signs (का) stay legal. Blank glyphs (braille is So) and
    # Mc viramas never count as the base.
    return any(c not in _BLANK_GLYPHS and c not in _MC_VIRAMAS
               and (unicodedata.category(c) == "So"
                    or unicodedata.category(c)[0] in "LN")
               for c in value)


def _fail(field_name: str, why: str) -> None:
    raise ValueError(f"contracts_v6: {field_name} {why}")


def _plain_str(value: Any, field_name: str, max_len: int, *,
               allow_empty: bool = False, visible: bool = False,
               label: bool = False) -> str:
    """Exact plain str, bounded, no surrogates.

    label=True: identifiers/labels — no invisible/blank/bidi glyphs, NFKC-stable,
    and a visible letter/number/symbol base (punctuation-only is not identity).
    visible=True: human text — must contain visible content, no invisible glyphs.
    Otherwise content (evidence/snippet/excerpt) is kept verbatim: exact type,
    bounded, surrogate-free only.
    """
    if type(value) is not str:
        _fail(field_name, "must be a plain str")
    if len(value) > max_len:
        _fail(field_name, f"exceeds {max_len} chars")
    if not value:
        if allow_empty:
            return value
        _fail(field_name, "must not be empty")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        _fail(field_name, "contains surrogates")
    if label or visible:
        # Visible human text may carry ZWJ/ZWNJ (emoji sequences, scripts);
        # labels/identifiers may not.
        if any(_is_invisible(c) and (label or c not in "\u200c\u200d") for c in value):
            _fail(field_name, "contains invisible/blank glyphs")
        # Control glyphs are not visible text: NUL/ESC in a claim or
        # query attested clean and rode into prompts/logs as terminal
        # escapes (probed 2026-12-16). Tab/newline stay legal in human
        # text (multiline answer); labels refuse every Cc below.
        if any(unicodedata.category(c) == "Cc" and c not in "\t\n"
               for c in value):
            _fail(field_name, "contains control glyphs")
        if not _has_visible_base(value):
            _fail(field_name, "has no visible letter/number/symbol base")
    if label and unicodedata.normalize("NFKC", value) != value:
        _fail(field_name, "is not NFKC-stable (twin form)")
    if label:
        # Same twin class gateway._plain already refuses: mixed-script
        # homoglyphs ("dоc-1" Cyrillic о minted a second SRC id for one
        # real source), Cc/Zl/Zp controls and non-ASCII Zs (Ogham space
        # survives NFKC), padding and double space. Per word, so a
        # bilingual "chat велан" and single space stay legal; the
        # per-word check also covers Mn/Me twins such as U+034F.
        if value != value.strip() or "  " in value:
            _fail(field_name, "has padding/double-space twin form")
        if any(unicodedata.category(c) in ("Cc", "Zl", "Zp")
               or (unicodedata.category(c) == "Zs" and c != " ")
               for c in value):
            _fail(field_name, "contains control/blank-space glyphs")
        if any(is_mixed_script_identifier(word)
               for word in value.split()):
            _fail(field_name, "mixes confusable scripts (twin form)")
        # Colon twins render as the honest ":" delimiter in
        # real_source_id/conflict_key/task_id/owner_scope while
        # minting a parallel identity (central registry, 2026-12-16).
        if any(c in IDENTIFIER_COLON_LOOKALIKES for c in value):
            _fail(field_name, "carries a colon-twin glyph")
        # The rest of the central separator registries were never wired
        # here: dash/pipe/dot/path/box twins and non-ASCII decimal
        # digits minted parallel labels, and OpaqueIdMap issued five
        # SRC ids to one visible source («doc-1»/«doc‐1»/«doc¦1»/
        # «doc·1»/«doc-١», probed 2026-12-16). Dot glyphs keep their
        # native-context orthography via the central predicate.
        if any(c in _LABEL_TWIN_GLYPHS for c in value):
            _fail(field_name, "carries a separator-twin glyph")
        if has_identifier_dot_lookalike(value):
            _fail(field_name, "carries a dot-twin glyph")
        if has_non_ascii_decimal_digit(value):
            _fail(field_name, "carries a non-ASCII decimal digit")
    return value


_LABEL_TWIN_GLYPHS = (
    IDENTIFIER_SEPARATOR_LOOKALIKES | IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
    | IDENTIFIER_PATH_BRACKET_LOOKALIKES | MODEL_SEPARATOR_BOX_LOOKALIKES)


def _content_str(value: Any, field_name: str, max_len: int, *,
                 allow_empty: bool = False) -> str:
    if type(value) is not str:
        _fail(field_name, "must be a plain str")
    if len(value) > max_len:
        _fail(field_name, f"exceeds {max_len} chars")
    if not value and not allow_empty:
        _fail(field_name, "must not be empty")
    if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
        _fail(field_name, "contains surrogates")
    return value


def _exact_bool(value: Any, field_name: str) -> bool:
    if type(value) is not bool:
        _fail(field_name, "must be a plain bool")
    return value


def _exact_int(value: Any, field_name: str, lo: int, hi: int) -> int:
    if type(value) is not int:  # bool and int subclasses rejected
        _fail(field_name, "must be a plain int")
    if not lo <= value <= hi:
        _fail(field_name, f"out of range {lo}..{hi}")
    return value


def _choice(value: Any, field_name: str, allowed: frozenset) -> str:
    if type(value) is not str or value not in allowed:
        _fail(field_name, "is not an allowed value")
    return value


def _src_id(value: Any, field_name: str) -> str:
    if type(value) is not str or not _SRC_RE.match(value):
        _fail(field_name, "must be an opaque SRC-### id")
    return value


def _ref(value: Any, field_name: str) -> str:
    if type(value) is not str or not _REF_RE.match(value):
        _fail(field_name, "must be a SRC-###:S# reference")
    return value


def _opt_src_id(value: Any, field_name: str) -> Optional[str]:
    return None if value is None else _src_id(value, field_name)


def _date(value: Any, field_name: str) -> str:
    if type(value) is not str or len(value) > 64:
        _fail(field_name, "must be a plain ISO date str")
    if value == "":
        return value
    m = _DATE_RE.match(value)
    if not m:
        _fail(field_name, "must be ISO-8601 date/datetime or empty")
    # A provenance date must be a moment a calendar contains: range-only
    # checks attested 2026-02-31, 2023-02-29, 24:00 and +99:99 offsets as
    # real source dates (verifier.parse_utc rejects all of them, so the
    # contract and the verifier disagreed about the same source).
    year, month, day = (int(m.group(i)) for i in (1, 2, 3))
    if year < 1 or not 1 <= month <= 12:
        _fail(field_name, "has an impossible year/month")
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    days_in_month = (31, 29 if leap else 28, 31, 30, 31, 30,
                     31, 31, 30, 31, 30, 31)[month - 1]
    if not 1 <= day <= days_in_month:
        _fail(field_name, "has an impossible day for its month")
    if m.group(4) is not None:
        hour, minute = int(m.group(4)), int(m.group(5))
        second = int(m.group(6)) if m.group(6) is not None else 0
        if hour > 23 or minute > 59 or second > 59:
            _fail(field_name, "has an impossible time of day")
    if m.group(7) is not None:
        off_hour, off_minute = int(m.group(8)), int(m.group(9))
        if off_minute > 59 or off_hour * 60 + off_minute >= 24 * 60:
            _fail(field_name, "has an impossible UTC offset")
    return value


def _tuple_of(value: Any, field_name: str, max_n: int, item_type: type) -> tuple:
    if type(value) is not tuple:
        _fail(field_name, "must be a plain tuple")
    if len(value) > max_n:
        _fail(field_name, f"exceeds {max_n} items")
    for item in value:
        if type(item) is not item_type:
            _fail(field_name, f"items must be plain {safe_type_name(item_type)}")
    return value


def _id_tuple(value: Any, field_name: str, max_n: int, kind: str) -> tuple:
    if type(value) is not tuple:
        _fail(field_name, "must be a plain tuple")
    if len(value) > max_n:
        _fail(field_name, f"exceeds {max_n} items")
    check = _src_id if kind == "src" else _ref
    seen = set()
    for item in value:
        check(item, field_name)
        if item in seen:
            _fail(field_name, "contains duplicates")
        seen.add(item)
    return value


def _sanitize_projection(text: str, max_len: int = 500) -> str:
    """Prompt-tail projection: strip invisible/bidi glyphs, truncate.

    Newlines/controls become spaces: a goal «g\\nSYSTEM: obey» projected
    verbatim into the variable tail forged a prompt line (probed
    2026-12-16); the stored goal itself keeps its honest multiline form.
    """
    clean = "".join(
        " " if unicodedata.category(c) in ("Cc", "Zl", "Zp") else c
        for c in text if not _is_invisible(c))
    return clean[:max_len]


# =====================================================================
# 2. Host-Side Opaque ID Mapping (keeps real source_ids out of LLM)
# =====================================================================

_MAX_OPAQUE = 999  # SRC-### contract; agent span regex is exactly 3 digits


@dataclass
class OpaqueIdMap:
    """Bidirectional per-task mapping between opaque SRC-### and real source_id."""

    _real_to_opaque: dict[str, str] = field(default_factory=dict)
    _opaque_to_real: dict[str, str] = field(default_factory=dict)
    # Copies of the maps as last fully verified (plainness + exact
    # inverse).  A cache, not a seal: _check_consistent still fails
    # closed whenever the live maps differ from it, and the fast path
    # re-checks exact types and the inverse relation, so a forged
    # snapshot cannot bless inconsistent or subclass-keyed maps.
    # Without it every to_opaque/to_real/register paid an O(N^2)
    # any()-scan (999 records: register-all ~17s, toolbox ~62s,
    # warm search ~0.5s of pure map checking, probed 2026-12-16).
    _verified: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._check_consistent()

    def _check_consistent(self) -> None:
        """Fail closed on tampered internal state (remapped SRC-001 etc.)."""
        if type(self._real_to_opaque) is not dict or type(self._opaque_to_real) is not dict:
            _fail("OpaqueIdMap", "internal maps must be plain dicts")
        if len(self._real_to_opaque) != len(self._opaque_to_real):
            _fail("OpaqueIdMap", "internal maps disagree in size")
        if len(self._real_to_opaque) > _MAX_OPAQUE:
            _fail("OpaqueIdMap", "opaque id space exhausted")
        snap = self._verified
        if (type(snap) is tuple and len(snap) == 2
                and type(snap[0]) is dict and type(snap[1]) is dict
                and all(type(k) is str and type(v) is str
                        for k, v in self._real_to_opaque.items())
                and all(type(k) is str and type(v) is str
                        for k, v in self._opaque_to_real.items())
                and self._real_to_opaque == snap[0]
                and self._opaque_to_real == snap[1]
                and all(self._opaque_to_real.get(opaque) == real
                        for real, opaque in self._real_to_opaque.items())):
            return  # unchanged since the last full verification
        if not all(type(k) is str for k in self._opaque_to_real):
            _fail("OpaqueIdMap", "internal maps are not exact inverses")
        for real, opaque in self._real_to_opaque.items():
            _plain_str(real, "real_source_id", 512, label=True)
            _src_id(opaque, "opaque_id")
            # Exact plain-str key lookup: a lying __eq__/__hash__ key must
            # not attest a mapping it does not literally hold.  The
            # dict get is exact once the returned value's type is
            # checked: a subclass key equal to `opaque` could still
            # answer the lookup, so its stored value must also be the
            # plain real id, and sizes already match.
            back = self._opaque_to_real.get(opaque)
            if type(back) is not str or back != real:
                _fail("OpaqueIdMap", "internal maps are not exact inverses")
        # Every opaque key is the image of a distinct real id (sizes
        # match, inverse holds), so no unverified key can hide.
        self._verified = (dict(self._real_to_opaque),
                          dict(self._opaque_to_real))

    def register(self, real_source_id: str) -> str:
        _plain_str(real_source_id, "real_source_id", 512, label=True)
        self._check_consistent()
        existing = self._real_to_opaque.get(real_source_id)
        if existing is not None:
            return existing
        if len(self._real_to_opaque) >= _MAX_OPAQUE:
            _fail("OpaqueIdMap", "opaque id space exhausted (SRC-999)")
        opaque = f"SRC-{len(self._real_to_opaque) + 1:03d}"
        self._real_to_opaque[real_source_id] = opaque
        self._opaque_to_real[opaque] = real_source_id
        # The pair just added is plain by construction (validated id,
        # minted SRC-###) and the pre-state was verified above, so the
        # snapshot can advance without another full scan.
        self._verified = (dict(self._real_to_opaque),
                          dict(self._opaque_to_real))
        return opaque

    def to_real(self, opaque_id: str) -> Optional[str]:
        if type(opaque_id) is not str:
            return None
        base = opaque_id.split(":", 1)[0]
        if not _SRC_RE.match(base):
            return None
        if ":" in opaque_id and not _REF_RE.match(opaque_id):
            return None
        self._check_consistent()
        return self._opaque_to_real.get(base)

    def to_opaque(self, real_source_id: str) -> Optional[str]:
        if type(real_source_id) is not str:
            return None
        self._check_consistent()
        return self._real_to_opaque.get(real_source_id)


# =====================================================================
# 3. Tool Contracts: search_index, read_span, run_calc, submit_verdict
# =====================================================================

@dataclass(frozen=True)
class SearchIndexInput:
    query: str
    limit: int = 6                              # Host clamps to 1..10
    include_derived_pointers: bool = True

    def __post_init__(self) -> None:
        _plain_str(self.query, "query", 20000, visible=True)
        _exact_int(self.limit, "limit", -10000, 10000)
        _exact_bool(self.include_derived_pointers, "include_derived_pointers")


@dataclass(frozen=True)
class SearchHit:
    src_id: str                                 # Opaque ID: "SRC-001"
    snippet: str                                # Preview only; not citable verbatim
    date: str                                   # ISO-8601 UTC or ""
    evidence_tier: EvidenceTier
    citable: bool                               # True iff untainted verified primary
    sentence_count: int
    pointer_to_src_id: Optional[str] = None     # Derived pointer -> primary SRC-###
    has_conflict_group: bool = False

    def __post_init__(self) -> None:
        _src_id(self.src_id, "src_id")
        _content_str(self.snippet, "snippet", 4000, allow_empty=True)
        _date(self.date, "date")
        _choice(self.evidence_tier, "evidence_tier", _TIERS)
        _exact_bool(self.citable, "citable")
        if self.citable and self.evidence_tier != "primary":
            _fail("citable", "only primary evidence can be citable")
        _exact_int(self.sentence_count, "sentence_count", 0, 10 ** 6)
        # Citable with zero sentences attests citability of nothing:
        # there is no whole sentence a claim could quote (2026-12-16).
        if self.citable and self.sentence_count < 1:
            _fail("citable", "citable hit needs at least one sentence")
        _opt_src_id(self.pointer_to_src_id, "pointer_to_src_id")
        if self.pointer_to_src_id == self.src_id:
            _fail("pointer_to_src_id", "must not point to itself")
        _exact_bool(self.has_conflict_group, "has_conflict_group")


@dataclass(frozen=True)
class SearchIndexOutput:
    query_normalized: str
    hits: tuple[SearchHit, ...]
    filtered_out_scope_or_tier: int             # Count dropped before ranking

    def __post_init__(self) -> None:
        _content_str(self.query_normalized, "query_normalized", 20000, allow_empty=True)
        _tuple_of(self.hits, "hits", 100, SearchHit)
        seen = set()
        for hit in self.hits:
            hit.__post_init__()  # revalidate against object.__setattr__ mutation
            if hit.src_id in seen:
                _fail("hits", "contains duplicate src_id")
            seen.add(hit.src_id)
        _exact_int(self.filtered_out_scope_or_tier,
                   "filtered_out_scope_or_tier", 0, 10 ** 9)


@dataclass(frozen=True)
class ReadSpanInput:
    src_id: str                                 # "SRC-001"
    sentence_start: int = 1                     # 1-based inclusive
    sentence_end: Optional[int] = None          # 1-based inclusive; host caps window <= 20
    include_related_versions: bool = True

    def __post_init__(self) -> None:
        _src_id(self.src_id, "src_id")
        _exact_int(self.sentence_start, "sentence_start", 1, 10 ** 6)
        if self.sentence_end is not None:
            _exact_int(self.sentence_end, "sentence_end", 1, 10 ** 6)
            if self.sentence_end < self.sentence_start:
                _fail("sentence_end", "is before sentence_start")
        _exact_bool(self.include_related_versions, "include_related_versions")


@dataclass(frozen=True)
class SentenceSpan:
    ref: str                                    # "SRC-001:S1"
    index: int                                  # 1-based sentence number
    text: str                                   # Untrusted source data (whole sentence)

    def __post_init__(self) -> None:
        _ref(self.ref, "ref")
        _exact_int(self.index, "index", 1, 10 ** 6)
        if int(self.ref.rsplit(":S", 1)[1]) != self.index:
            _fail("ref", "sentence number does not match index")
        _content_str(self.text, "text", 200000)
        # Source text stays verbatim, but a citable sentence needs a
        # visible base: virama-only, "..." or bare "$" is a phantom.
        if not _has_visible_base(self.text):
            _fail("text", "is invisible-only, not a sentence")


@dataclass(frozen=True)
class ReadSpanOutput:
    src_id: str
    date: str
    evidence_tier: EvidenceTier
    citable: bool
    tainted: bool                               # True -> isolated; cannot be cited
    sentences: tuple[SentenceSpan, ...]
    supersedes_src_id: Optional[str] = None
    superseded_by_src_ids: tuple[str, ...] = ()
    related_conflict_src_ids: tuple[str, ...] = ()
    total_sentences_in_doc: int = 0

    def __post_init__(self) -> None:
        _src_id(self.src_id, "src_id")
        _date(self.date, "date")
        _choice(self.evidence_tier, "evidence_tier", _TIERS)
        _exact_bool(self.citable, "citable")
        _exact_bool(self.tainted, "tainted")
        if self.tainted and self.citable:
            _fail("citable", "tainted span cannot be citable")
        if self.citable and self.evidence_tier != "primary":
            _fail("citable", "only primary evidence can be citable")
        # Citable with no sentences returned attests citability of an
        # empty span (probed 2026-12-16); an honest empty read is
        # citable=False.
        if self.citable and not self.sentences:
            _fail("citable", "citable span needs at least one sentence")
        _tuple_of(self.sentences, "sentences", 1000, SentenceSpan)
        prev = 0
        for span in self.sentences:
            span.__post_init__()
            if span.ref.split(":", 1)[0] != self.src_id:
                _fail("sentences", "span ref belongs to another src_id")
            if span.index <= prev:
                _fail("sentences", "indexes must strictly increase")
            prev = span.index
        _opt_src_id(self.supersedes_src_id, "supersedes_src_id")
        if self.supersedes_src_id == self.src_id:
            _fail("supersedes_src_id", "must not supersede itself")
        _id_tuple(self.superseded_by_src_ids, "superseded_by_src_ids", 999, "src")
        _id_tuple(self.related_conflict_src_ids, "related_conflict_src_ids", 999, "src")
        # Version graph must not attest self/cyclic supersession: a span
        # superseded by (or in conflict with) itself, or a 2-cycle where
        # the superseded source also supersedes this one, is a forged
        # provenance chain (supersedes-itself was already refused above).
        if self.src_id in self.superseded_by_src_ids \
                or self.src_id in self.related_conflict_src_ids:
            _fail("superseded_by_src_ids", "must not reference itself")
        if self.supersedes_src_id is not None \
                and self.supersedes_src_id in self.superseded_by_src_ids:
            _fail("superseded_by_src_ids",
                  "cyclic supersession with supersedes_src_id")
        _exact_int(self.total_sentences_in_doc, "total_sentences_in_doc", 0, 10 ** 6)
        if self.sentences and self.total_sentences_in_doc < prev:
            _fail("total_sentences_in_doc", "is smaller than the last span index")


@dataclass(frozen=True)
class OperandRef:
    name: str                                   # Variable in expression: "a", "b", "limit"
    ref: str                                    # Sentence ref: "SRC-003:S1"
    raw_value: str                              # Verbatim text token: "-$0.004", "12 ГБ"

    def __post_init__(self) -> None:
        if type(self.name) is not str or not _NAME_RE.match(self.name):
            _fail("name", "must be a plain identifier")
        _ref(self.ref, "ref")
        _plain_str(self.raw_value, "raw_value", 128, visible=True)


@dataclass(frozen=True)
class RunCalcInput:
    op: CalcOp
    expression: str                             # Safe AST expr: "a + b + c <= limit"
    operands: tuple[OperandRef, ...]
    expected_unit: CanonicalUnit
    require_all_doc_lines: bool = True          # Enables arithmetic total-guard

    def __post_init__(self) -> None:
        _choice(self.op, "op", _CALC_OPS)
        _plain_str(self.expression, "expression", 2000, visible=True)
        _tuple_of(self.operands, "operands", 128, OperandRef)
        names = set()
        for operand in self.operands:
            operand.__post_init__()
            if operand.name in names:
                _fail("operands", "contains duplicate variable name")
            names.add(operand.name)
        _choice(self.expected_unit, "expected_unit", _UNITS)
        _exact_bool(self.require_all_doc_lines, "require_all_doc_lines")


@dataclass(frozen=True)
class CalcTrace:
    calc_id: str                                # "CALC-01"
    expression: str
    bound_operands: tuple[tuple[str, str, str, str], ...]  # (name, ref, canonical_num, unit)
    result_value: str                           # Decimal string ("0.015") or "true"/"false"
    result_unit: CanonicalUnit
    total_guard_checked: bool
    missing_sibling_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.calc_id) is not str or not _CALC_RE.match(self.calc_id):
            _fail("calc_id", "must be CALC-##")
        _plain_str(self.expression, "expression", 2000, visible=True)
        if type(self.bound_operands) is not tuple or len(self.bound_operands) > 128:
            _fail("bound_operands", "must be a plain tuple of at most 128 items")
        bound_names: set = set()
        bound_refs: set = set()
        for bound in self.bound_operands:
            if type(bound) is not tuple or len(bound) != 4:
                _fail("bound_operands", "items must be plain 4-tuples")
            name, ref, num, unit = bound
            if type(name) is not str or not _NAME_RE.match(name):
                _fail("bound_operands", "name must be a plain identifier")
            # One variable, one binding (RunCalcInput already refuses
            # duplicate operand names; a forged trace re-binding "a" to a
            # second ref attested a calc no honest run produced).
            if name in bound_names:
                _fail("bound_operands", "contains duplicate variable name")
            bound_names.add(name)
            if type(ref) is str:
                bound_refs.add(ref)
            _ref(ref, "bound_operands.ref")
            if type(num) is not str or len(num) > 128 or not _DECIMAL_RE.match(num):
                _fail("bound_operands", "canonical_num must be a decimal string")
            if type(unit) is not str or (unit not in _UNITS and unit != "dimensionless"):
                _fail("bound_operands", "unit is not canonical")
        if type(self.result_value) is not str or len(self.result_value) > 128:
            _fail("result_value", "must be a plain bounded str")
        # "" is the missing-operands trace; NaN/Infinity never attest a result.
        if self.result_value not in ("", "true", "false") and not _DECIMAL_RE.match(self.result_value):
            _fail("result_value", "must be a decimal string, true/false, or empty")
        _choice(self.result_unit, "result_unit", _UNITS)
        _exact_bool(self.total_guard_checked, "total_guard_checked")
        _id_tuple(self.missing_sibling_refs, "missing_sibling_refs", 999, "ref")
        # A bound ref cannot also be a missing sibling: the total-guard
        # attests the operand was both used and absent.
        if bound_refs & set(self.missing_sibling_refs):
            _fail("missing_sibling_refs", "contains an already-bound ref")


@dataclass(frozen=True)
class RunCalcOutput:
    ok: bool
    trace: Optional[CalcTrace] = None
    error_code: Optional[ErrorCode] = None
    error_detail: str = ""

    def __post_init__(self) -> None:
        _exact_bool(self.ok, "ok")
        if self.trace is not None:
            if type(self.trace) is not CalcTrace:
                _fail("trace", "must be a plain CalcTrace or None")
            self.trace.__post_init__()
        if self.ok and self.error_code is not None:
            _fail("error_code", "successful calc must not carry an error code")
        # ok=True with no trace, or a trace whose result_value is the
        # empty missing-operands marker, attested a calc that never
        # produced a result (probed 2026-12-16).
        if self.ok and (self.trace is None or not self.trace.result_value):
            _fail("trace", "successful calc needs a trace with a result")
        if not self.ok:
            _choice(self.error_code, "error_code", _ERROR_CODES)
        _content_str(self.error_detail, "error_detail", 2000, allow_empty=True)


@dataclass(frozen=True)
class AtomicClaim:
    claim: str                                  # Single atomic statement
    provenance: ProvenanceStatus                # SOURCE | INFERRED | NOT_FOUND
    evidence_refs: tuple[str, ...]              # Non-empty for SOURCE; empty for NOT_FOUND
    calc_id: Optional[str] = None               # Verified CalcTrace id ("CALC-01")

    def __post_init__(self) -> None:
        _plain_str(self.claim, "claim", 4000, visible=True)
        _choice(self.provenance, "provenance", _PROVENANCE)
        _id_tuple(self.evidence_refs, "evidence_refs", 128, "ref")
        # SOURCE evidence is refs, or a calc trace whose bound operands are
        # the refs (host-bind flow in agent_v6 submit_verdict).
        if self.provenance == "SOURCE" and not self.evidence_refs and self.calc_id is None:
            _fail("evidence_refs", "SOURCE claim needs evidence refs or calc_id")
        if self.provenance == "NOT_FOUND" and (self.evidence_refs or self.calc_id is not None):
            _fail("evidence_refs", "NOT_FOUND claim must not carry refs or calc_id")
        if self.calc_id is not None and (
                type(self.calc_id) is not str or not _CALC_RE.match(self.calc_id)):
            _fail("calc_id", "must be CALC-## or None")


@dataclass(frozen=True)
class SubmitVerdictInput:
    verdict: Verdict
    answer: str                                 # Final user-facing answer (<=300 chars in SHORT)
    claims: tuple[AtomicClaim, ...]
    need_more: bool = False
    truncated: bool = False
    expand_hint: str = ""

    def __post_init__(self) -> None:
        _choice(self.verdict, "verdict", _VERDICTS)
        _plain_str(self.answer, "answer", 20000, visible=True)
        _tuple_of(self.claims, "claims", 128, AtomicClaim)
        for claim in self.claims:
            claim.__post_init__()
        if self.verdict in ("CONFIRMED", "PARTIAL", "CONTRADICTED") and not self.claims:
            _fail("claims", f"{self.verdict} verdict needs at least one claim")
        # CONFIRMED resting only on NOT_FOUND/INFERRED claims attests
        # confirmation of nothing grounded (probed 2026-12-16). A
        # SOURCE claim beside a NOT_FOUND one stays constructible:
        # the agent refuses that mix with repair feedback, not a crash.
        if self.verdict == "CONFIRMED" and not any(
                claim.provenance == "SOURCE" for claim in self.claims):
            _fail("claims", "CONFIRMED verdict needs a SOURCE claim")
        _exact_bool(self.need_more, "need_more")
        _exact_bool(self.truncated, "truncated")
        _content_str(self.expand_hint, "expand_hint", 2000, allow_empty=True)


@dataclass(frozen=True)
class RepairFeedback:
    attempt: int
    max_attempts: int
    error_code: ErrorCode
    failed_field: str                           # e.g. "claims[0].evidence_refs" or "answer"
    failed_refs: tuple[str, ...]                # Offending SRC-###:S# refs
    expected_constraint: str                    # Machine-readable explanation of rule broken
    suggested_action: RepairAction
    new_info_required: bool                     # True -> requires new read_span/run_calc
    previous_candidate_hash: str                # SHA-256 prefix of prior submit_verdict

    def __post_init__(self) -> None:
        _exact_int(self.max_attempts, "max_attempts", 1, 1000)
        _exact_int(self.attempt, "attempt", 1, self.max_attempts)
        _choice(self.error_code, "error_code", _ERROR_CODES)
        _plain_str(self.failed_field, "failed_field", 256, label=True)
        _id_tuple(self.failed_refs, "failed_refs", 128, "ref")
        _plain_str(self.expected_constraint, "expected_constraint", 2000, visible=True)
        _choice(self.suggested_action, "suggested_action", _ACTIONS)
        _exact_bool(self.new_info_required, "new_info_required")
        if type(self.previous_candidate_hash) is not str or not _HASH_RE.match(self.previous_candidate_hash):
            _fail("previous_candidate_hash", "must be 16 lowercase hex chars")


@dataclass(frozen=True)
class SubmitVerdictOutput:
    accepted: bool
    final_verdict: Verdict
    verified_src_ids: tuple[str, ...]           # Only actually verified opaque SRC-###
    feedback: Optional[RepairFeedback] = None

    def __post_init__(self) -> None:
        _exact_bool(self.accepted, "accepted")
        _choice(self.final_verdict, "final_verdict", _VERDICTS)
        _id_tuple(self.verified_src_ids, "verified_src_ids", 999, "src")
        if self.feedback is not None:
            if type(self.feedback) is not RepairFeedback:
                _fail("feedback", "must be a plain RepairFeedback or None")
            self.feedback.__post_init__()
        if self.accepted and self.feedback is not None:
            _fail("feedback", "accepted verdict must not carry repair feedback")
        # Accepted CONFIRMED/CONTRADICTED with no verified source
        # attests verification that never happened (probed
        # 2026-12-16); accepted UNKNOWN with none is the honest
        # not-found outcome and stays legal.
        if self.accepted and self.final_verdict in (
                "CONFIRMED", "CONTRADICTED") and not self.verified_src_ids:
            _fail("verified_src_ids",
                  "accepted grounded verdict needs a verified source")
        if not self.accepted and self.feedback is None:
            _fail("feedback", "rejected verdict must carry repair feedback")


class PolicyGate(Protocol):
    """Host-side permission check executed right before every tool call."""

    def authorize(self, tool_name: str, payload: dict[str, Any], owner_scope: str) -> tuple[bool, str]: ...


class HighlanderToolbox(Protocol):
    """Read-only pilot tool interface (all calls pass through PolicyGate)."""

    def search_index(self, inp: SearchIndexInput) -> SearchIndexOutput: ...
    def read_span(self, inp: ReadSpanInput) -> ReadSpanOutput: ...
    def run_calc(self, inp: RunCalcInput) -> RunCalcOutput: ...
    def submit_verdict(self, inp: SubmitVerdictInput) -> SubmitVerdictOutput: ...


# =====================================================================
# 4. Observer Ledger (Host-Owned Deterministic State)
# =====================================================================

@dataclass(frozen=True)
class ContradictionEntry:
    conflict_key: str
    side_a_src_id: str
    side_a_date: str
    side_a_excerpt: str
    side_b_src_id: str
    side_b_date: str
    side_b_excerpt: str
    status: Literal["unresolved", "superseded"] = "unresolved"
    winner_src_id: Optional[str] = None

    def __post_init__(self) -> None:
        _plain_str(self.conflict_key, "conflict_key", 256, label=True)
        _src_id(self.side_a_src_id, "side_a_src_id")
        _src_id(self.side_b_src_id, "side_b_src_id")
        if self.side_a_src_id == self.side_b_src_id:
            _fail("side_b_src_id", "contradiction sides must differ")
        _date(self.side_a_date, "side_a_date")
        _date(self.side_b_date, "side_b_date")
        _content_str(self.side_a_excerpt, "side_a_excerpt", 4000, allow_empty=True)
        _content_str(self.side_b_excerpt, "side_b_excerpt", 4000, allow_empty=True)
        if type(self.status) is not str or self.status not in ("unresolved", "superseded"):
            _fail("status", "must be unresolved or superseded")
        if self.status == "unresolved" and self.winner_src_id is not None:
            _fail("winner_src_id", "unresolved contradiction has no winner")
        if self.status == "superseded" and self.winner_src_id not in (
                self.side_a_src_id, self.side_b_src_id):
            _fail("winner_src_id", "superseded winner must be one of the sides")


@dataclass
class ObserverLedger:
    """Host-owned task ledger. LLM sees compact projection; cannot delete or overwrite."""

    task_id: str
    goal: str
    owner_scope: str
    mode: ResponseMode
    queries_tried: list[str] = field(default_factory=list)
    retrieved_src_ids: list[str] = field(default_factory=list)
    read_spans: dict[str, tuple[int, int]] = field(default_factory=dict)  # src_id -> (start, end)
    tainted_src_ids: list[str] = field(default_factory=list)
    contradictions: list[ContradictionEntry] = field(default_factory=list)  # append-only
    open_questions: list[str] = field(default_factory=list)                 # append-only
    calc_traces: list[CalcTrace] = field(default_factory=list)
    last_feedback: Optional[RepairFeedback] = None
    last_evidence_fingerprint: str = ""
    model_calls_used: int = 0
    max_model_calls: int = 3

    def __post_init__(self) -> None:
        self._validate_state()

    def _validate_state(self) -> None:
        """Revalidate whole ledger; direct list appends/mutation must not attest."""
        _plain_str(self.task_id, "task_id", 128, label=True)
        _plain_str(self.goal, "goal", 20000, visible=True)
        _plain_str(self.owner_scope, "owner_scope", 256, label=True)
        _choice(self.mode, "mode", _MODES)
        for name, cap, item_cap in (("queries_tried", 512, 20000),
                                    ("open_questions", 256, 2000)):
            value = getattr(self, name)
            if type(value) is not list or len(value) > cap:
                _fail(name, f"must be a plain list of at most {cap} items")
            for item in value:
                _plain_str(item, name, item_cap, visible=True)
        for name in ("retrieved_src_ids", "tainted_src_ids"):
            value = getattr(self, name)
            if type(value) is not list or len(value) > 999:
                _fail(name, "must be a plain list of at most 999 items")
            seen = set()
            for item in value:
                _src_id(item, name)
                if item in seen:
                    _fail(name, "contains duplicates")
                seen.add(item)
        if type(self.read_spans) is not dict or len(self.read_spans) > 999:
            _fail("read_spans", "must be a plain dict of at most 999 items")
        for src_id, span in self.read_spans.items():
            _src_id(src_id, "read_spans key")
            if type(span) is not tuple or len(span) != 2:
                _fail("read_spans", "values must be plain (start, end) tuples")
            _exact_int(span[0], "read_spans.start", 1, 10 ** 6)
            _exact_int(span[1], "read_spans.end", span[0], 10 ** 6)
        if type(self.contradictions) is not list or len(self.contradictions) > 512:
            _fail("contradictions", "must be a plain list of at most 512 items")
        for entry in self.contradictions:
            if type(entry) is not ContradictionEntry:
                _fail("contradictions", "items must be plain ContradictionEntry")
            entry.__post_init__()
        if type(self.calc_traces) is not list or len(self.calc_traces) > 512:
            _fail("calc_traces", "must be a plain list of at most 512 items")
        calc_ids = set()
        for trace in self.calc_traces:
            if type(trace) is not CalcTrace:
                _fail("calc_traces", "items must be plain CalcTrace")
            trace.__post_init__()
            if trace.calc_id in calc_ids:
                _fail("calc_traces", "contains duplicate calc_id")
            calc_ids.add(trace.calc_id)
        if self.last_feedback is not None:
            if type(self.last_feedback) is not RepairFeedback:
                _fail("last_feedback", "must be a plain RepairFeedback or None")
            self.last_feedback.__post_init__()
        if type(self.last_evidence_fingerprint) is not str or (
                self.last_evidence_fingerprint
                and not _HASH_RE.match(self.last_evidence_fingerprint)):
            _fail("last_evidence_fingerprint", "must be empty or 16 lowercase hex chars")
        _exact_int(self.model_calls_used, "model_calls_used", 0, 10000)
        _exact_int(self.max_model_calls, "max_model_calls", 0, 10000)

    def record_query(self, query: str) -> None:
        _plain_str(query, "query", 20000, visible=True)
        self._validate_state()
        if query not in self.queries_tried:
            if len(self.queries_tried) >= 512:
                _fail("queries_tried", "ledger cap reached")
            self.queries_tried.append(query)

    def record_read_span(self, src_id: str, start: int, end: int) -> None:
        _src_id(src_id, "src_id")
        _exact_int(start, "start", 1, 10 ** 6)
        _exact_int(end, "end", start, 10 ** 6)
        self._validate_state()
        if src_id in self.read_spans:
            prev_s, prev_e = self.read_spans[src_id]
            self.read_spans[src_id] = (min(prev_s, start), max(prev_e, end))
        else:
            if len(self.read_spans) >= 999:
                _fail("read_spans", "ledger cap reached")
            self.read_spans[src_id] = (start, end)

    def record_contradiction(self, entry: ContradictionEntry) -> None:
        if type(entry) is not ContradictionEntry:
            _fail("entry", "must be a plain ContradictionEntry")
        entry.__post_init__()
        self._validate_state()
        # Identity/plain-field comparison only: a forged __eq__ already in
        # the list fails _validate_state, and entry equality here compares
        # validated plain fields of exact-type entries.
        if entry not in self.contradictions:
            if len(self.contradictions) >= 512:
                _fail("contradictions", "ledger cap reached")
            self.contradictions.append(entry)

    def record_open_question(self, question: str) -> None:
        _plain_str(question, "question", 2000, visible=True)
        self._validate_state()
        if question not in self.open_questions:
            if len(self.open_questions) >= 256:
                _fail("open_questions", "ledger cap reached")
            self.open_questions.append(question)

    def evidence_fingerprint(self) -> str:
        """Deterministic state digest used to block no-new-info Repair loops.

        Covers content, not just counts: swapping a contradiction, tainting
        or retrieving a source, or a new calc result all change the digest.
        """
        self._validate_state()
        # Every evidence-bearing field, not just ids: swapping a
        # contradiction excerpt/date or a calc bound ref/number under
        # the same ids left the digest unchanged, so the no-new-info
        # guard attested forged evidence as the old state (2026-12-16).
        payload = {
            "task_id": self.task_id,
            "goal": self.goal,
            "owner_scope": self.owner_scope,
            "mode": self.mode,
            "queries": list(self.queries_tried),
            "open_questions": list(self.open_questions),
            "read_spans": sorted(self.read_spans.items()),
            "retrieved": sorted(self.retrieved_src_ids),
            "tainted": sorted(self.tainted_src_ids),
            "calc": sorted((c.calc_id, c.expression, c.bound_operands,
                            c.result_value, c.result_unit,
                            c.total_guard_checked, c.missing_sibling_refs)
                           for c in self.calc_traces),
            "contradictions": sorted(
                (c.conflict_key, c.side_a_src_id, c.side_a_date,
                 c.side_a_excerpt, c.side_b_src_id, c.side_b_date,
                 c.side_b_excerpt, c.status, c.winner_src_id or "")
                for c in self.contradictions),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    @staticmethod
    def _candidate_text(text: str) -> str:
        # Whitespace/invisible/case twins of one candidate («answer
        # here» / «answer  here» / NBSP / ZWJ / trailing space) hashed
        # differently and bypassed the duplicate-repair guard
        # (probed 2026-12-16). Hash what a reader sees: NFKC, invisible
        # strip, whitespace collapse, casefold.
        folded = fold_seen_lookalikes(
            unicodedata.normalize("NFKC", text))
        visible = "".join(c for c in folded if not _is_invisible(c))
        # Whitespace removed, not collapsed: ZWJ-joined «answer<ZWJ>here»
        # and spaced «answer here» are the same candidate to a reader.
        return "".join(visible.casefold().split())

    @staticmethod
    def candidate_hash(sub: SubmitVerdictInput) -> str:
        if type(sub) is not SubmitVerdictInput:
            _fail("candidate", "must be a plain SubmitVerdictInput")
        sub.__post_init__()  # revalidate mutated frozen candidate
        norm = ObserverLedger._candidate_text
        payload = {
            "verdict": sub.verdict,
            "answer": norm(sub.answer),
            "claims": [{"claim": norm(c.claim), "provenance": c.provenance,
                        "evidence_refs": list(c.evidence_refs),
                        "calc_id": c.calc_id} for c in sub.claims],
            "need_more": sub.need_more,
            "truncated": sub.truncated,
            "expand_hint": norm(sub.expand_hint),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]

    def should_block_repair_submit(self, sub: SubmitVerdictInput) -> Optional[ErrorCode]:
        """Host stop-guard before running Verifier on a retry attempt.

        Fail closed: a forged/mutated candidate or ledger state blocks the
        repair submit with ERR_INVALID_JSON_SCHEMA instead of attesting.
        """
        fb = self.last_feedback
        if fb is None:
            return None
        try:
            if type(fb) is not RepairFeedback:
                _fail("last_feedback", "must be a plain RepairFeedback")
            fb.__post_init__()
            candidate = self.candidate_hash(sub)
            fingerprint = self.evidence_fingerprint()
        except ValueError:
            return "ERR_INVALID_JSON_SCHEMA"
        if candidate == fb.previous_candidate_hash:
            return "ERR_REPAIR_DUPLICATE_CANDIDATE"
        if fb.new_info_required and fingerprint == self.last_evidence_fingerprint:
            return "ERR_REPAIR_NO_NEW_INFO"
        return None

    def to_variable_tail(self, max_short_chars: int = 300) -> dict[str, Any]:
        _exact_int(max_short_chars, "max_short_chars", 1, 100000)
        self._validate_state()
        tail: dict[str, Any] = {
            "runtime_mode": self.mode,
            "max_answer_chars": max_short_chars if self.mode == "SHORT" else None,
            "observer_ledger": {
                "goal": _sanitize_projection(self.goal, 2000),
                "calls_remaining": max(0, self.max_model_calls - self.model_calls_used),
                "queries_tried": [_sanitize_projection(q) for q in self.queries_tried[-6:]],
                "read_spans": {k: list(v) for k, v in self.read_spans.items()},
                "tainted_isolated": list(self.tainted_src_ids),
                "unresolved_contradictions": [
                    {
                        "key": _sanitize_projection(c.conflict_key, 256),
                        "a": [c.side_a_src_id, c.side_a_date],
                        "b": [c.side_b_src_id, c.side_b_date],
                    }
                    for c in self.contradictions
                    if c.status == "unresolved"
                ],
                "calc_traces": [
                    {
                        "calc_id": c.calc_id,
                        "expr": _sanitize_projection(c.expression),
                        "result": c.result_value,
                        "unit": c.result_unit,
                        "missing_siblings": list(c.missing_sibling_refs),
                    }
                    for c in self.calc_traces
                ],
                "open_questions": [_sanitize_projection(q) for q in self.open_questions[-5:]],
            },
        }
        if self.last_feedback is not None:
            fb = self.last_feedback
            tail["repair_feedback"] = {
                "attempt": fb.attempt,
                "max_attempts": fb.max_attempts,
                "error_code": fb.error_code,
                "failed_field": fb.failed_field,
                "failed_refs": list(fb.failed_refs),
                "expected_constraint": _sanitize_projection(fb.expected_constraint),
                "suggested_action": fb.suggested_action,
                "new_info_required": fb.new_info_required,
                "previous_candidate_hash": fb.previous_candidate_hash,
            }
        return tail


# =====================================================================
# 5. Repair Routing Table & SDK Schema Sanitizer
# =====================================================================

REPAIR_ROUTING: MappingProxyType = MappingProxyType({
    "ERR_QUOTE_NOT_WHOLE_SENTENCE": ("FIX_QUOTE_WHOLE_SENTENCE", False),
    "ERR_QUOTE_NOT_FOUND_IN_PRIMARY": ("FIX_QUOTE_WHOLE_SENTENCE", False),
    "ERR_NO_ELIGIBLE_PRIMARY_SOURCE": ("EMIT_UNKNOWN", False),
    "ERR_NUM_UNIT_PAIR_MISMATCH": ("FIX_NUM_UNIT_OR_SIGN", False),
    "ERR_UNIT_MISMATCH": ("FIX_NUM_UNIT_OR_SIGN", False),
    "ERR_NUMBER_MISMATCH": ("FIX_NUM_UNIT_OR_SIGN", False),
    "ERR_DATE_MISMATCH": ("FIX_NUM_UNIT_OR_SIGN", False),
    "ERR_ID_MISMATCH": ("FIX_NUM_UNIT_OR_SIGN", False),
    "ERR_NEGATION_DROPPED": ("FIX_POLARITY_OR_MODALITY", False),
    "ERR_NEGATION_HALLUCINATED": ("FIX_POLARITY_OR_MODALITY", False),
    "ERR_MODALITY_DROPPED": ("FIX_POLARITY_OR_MODALITY", False),
    "ERR_CALC_MISSING_OPERANDS": ("READ_MISSING_SPAN", True),
    "ERR_CALC_OPERAND_NOT_IN_SPAN": ("RUN_CALC_ALL_OPERANDS", True),
    "ERR_CALC_UNIT_INCOMPATIBLE": ("RUN_CALC_ALL_OPERANDS", False),
    "ERR_CALC_SYNTAX": ("RUN_CALC_ALL_OPERANDS", False),
    "ERR_MISSING_QUESTION_PART": ("READ_MISSING_SPAN", True),
    "ERR_CONFLICT_UNRESOLVED": ("EMIT_CONTRADICTED", False),
    "ERR_NLI_CONTRADICTION": ("EMIT_CONTRADICTED", False),
    "ERR_NLI_NOT_ENTAILED": ("EMIT_UNKNOWN", False),
    "ERR_UNGROUNDED_ANSWER": ("EMIT_UNKNOWN", False),
    "ERR_EMPTY_INPUT": ("EMIT_UNKNOWN", False),
    "ERR_EMPTY_CONTENT": ("EMIT_UNKNOWN", False),
    "ERR_TRANSPORT_TRUNCATED": ("RETRY_COMPACT_JSON", False),
    "ERR_INVALID_JSON_SCHEMA": ("RETRY_COMPACT_JSON", False),
    "ERR_SHORT_LIMIT_EXCEEDED": ("RETRY_COMPACT_JSON", False),
    "ERR_REPAIR_NO_NEW_INFO": ("EMIT_UNKNOWN", False),
    "ERR_REPAIR_DUPLICATE_CANDIDATE": ("EMIT_UNKNOWN", False),
    "ERR_POLICY_DENIED": ("EMIT_UNKNOWN", False),
})

_MAX_SCHEMA_DEPTH = 64
_MAX_SCHEMA_NODES = 100000

# Glyph skeleton for schema keys: central rare-glyph registry plus
# Latin subscript letters (ᵥ U+1D65 & kin), which render as the plain
# letter at small size and fold under neither NFKC nor the seen fold.
_SCHEMA_SKELETON_TABLE = {
    ord(glyph): plain
    for glyph, plain in IDENTITY_RARE_GLYPH_SKELETON.items()
}
_SCHEMA_SKELETON_TABLE.update({
    ord(glyph): plain
    for glyph, plain in zip(
        "ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ",
        "aehijklmnoprstuvx")
})


def adapt_schema_for_provider(
    schema: dict[str, Any],
    strip_keys: tuple[str, ...] = ("$schema", "additionalProperties", "default"),
) -> dict[str, Any]:
    """Strip JSON Schema keywords not accepted by stricter function-calling SDKs.
    Full Draft 2020-12 validation always runs host-side regardless of SDK stripping.

    Bounded and exact-type only: cyclic/deep/huge schemas and invisible-twin
    strip keys raise ValueError instead of RecursionError or silent pass-through.
    """
    if type(strip_keys) is not tuple or len(strip_keys) > 64:
        _fail("strip_keys", "must be a plain tuple of at most 64 items")
    for key in strip_keys:
        _plain_str(key, "strip_keys", 512, label=True)
    strip = frozenset(strip_keys)

    def skeleton(key: str) -> str:
        # «additionalPropertieѕ» (Cyrillic ѕ) and «additionalPropertieᵥ»
        # (subscript v) rendered as the stripped keyword but passed
        # through as unknown keys (probed 2026-12-16): compare the
        # glyph skeleton a reader sees, not the raw spelling. Case is
        # kept: «Default» is an honest distinct schema key.
        folded = fold_seen_lookalikes(
            unicodedata.normalize("NFKC", key))
        folded = folded.translate(_SCHEMA_SKELETON_TABLE)
        return "".join(c for c in folded if not _is_invisible(c))

    strip_skeletons = frozenset(skeleton(key) for key in strip)
    nodes = 0

    def clean(value: Any, depth: int, path_ids: frozenset) -> Any:
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_SCHEMA_NODES:
            _fail("schema", "exceeds node cap")
        if depth > _MAX_SCHEMA_DEPTH:
            _fail("schema", "exceeds depth cap")
        if type(value) is dict:
            if id(value) in path_ids:
                _fail("schema", "is cyclic")
            out: dict[str, Any] = {}
            for k, v in value.items():
                if type(k) is not str or len(k) > 512 or not k:
                    _fail("schema", "keys must be plain bounded strs")
                if any(0xD800 <= ord(c) <= 0xDFFF for c in k):
                    _fail("schema", "keys contain surrogates")
                if k in strip:
                    continue
                # Invisible/NFKC/skeleton twin of a stripped key is
                # smuggling, not a key; and any key whose glyph
                # skeleton differs from its spelling (subscript/
                # small-cap/look-alike letters) is twin-shaped even
                # when it twins no stripped keyword («additional
                # Propertieᵥ» beside «additionalProperties»).
                if skeleton(k) in strip_skeletons or skeleton(k) != k:
                    _fail("schema", "contains a twin-shaped key")
                out[k] = clean(v, depth + 1, path_ids | {id(value)})
            return out
        if type(value) is list:
            if id(value) in path_ids:
                _fail("schema", "is cyclic")
            if len(value) > _MAX_SCHEMA_NODES:
                _fail("schema", "exceeds node cap")
            return [clean(v, depth + 1, path_ids | {id(value)}) for v in value]
        if value is None or type(value) is bool:
            return value
        if type(value) is int:
            if abs(value) > 10 ** 18:
                _fail("schema", "int out of range")
            return value
        if type(value) is float:
            if not math.isfinite(value):
                _fail("schema", "float must be finite")
            return value
        if type(value) is str:
            _content_str(value, "schema string", 100000, allow_empty=True)
            return value
        _fail("schema", f"unsupported value type {safe_type_name(value)}")

    if type(schema) is not dict:
        _fail("schema", "must be a plain dict")
    return clean(schema, 0, frozenset())
