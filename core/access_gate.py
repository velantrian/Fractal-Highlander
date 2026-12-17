"""Deterministic recipient gate before the model (MemArena lesson).

Permission is not a prompt label: in MemArena even explicit
[access:DENY] markers still leaked 71-99%, and ordinary backends only
looked private because retrieval failed. The gate therefore runs on
the host, before any packet is rendered: a denied fact's text never
enters the model context at all. The decision is retrieval-independent,
so an Oracle fact handed in directly is gated exactly the same way.

Ego-centric rule: a fact the owner never observed is not the owner's
agent's to know, even if someone lists the owner as a recipient.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import unicodedata
from dataclasses import dataclass, field

from core.prompt_boundary import serialize_prompt_payload
from core.text_utils import (FORMAT_MN_GLYPHS,
                             IDENTITY_RARE_GLYPH_SKELETON,
                             IDENTIFIER_COLON_LOOKALIKES,
                             IDENTIFIER_PATH_BRACKET_LOOKALIKES,
                             IDENTIFIER_SEPARATOR_LOOKALIKES,
                             MODEL_SEPARATOR_BOX_LOOKALIKES,
                             has_identifier_dot_lookalike,
                             has_non_ascii_decimal_digit,
                             is_mixed_script_identifier)

_BLANK_GLYPHS = frozenset("\u115f\u1160\u2800\u303f\ufffc\U00013441\U00013442\U0001d159")

_MAX_ID = 256
_MAX_TEXT = 200_000
_MAX_PEOPLE = 1_000


def _safe_what(what) -> str:
    # The label is interpolated into every refusal message, so a
    # hostile label object escaped verbatim via __format__
    # (KeyboardInterrupt carrying a secret) and a huge label
    # inflated the error unboundedly (probed 2026-12-17). Only a
    # short plain label is ever rendered; anything else is "id".
    if type(what) is str and 1 <= len(what) <= 64 \
            and all(32 <= ord(ch) < 127 for ch in what):
        return what
    return "id"


def _plain_id(value, what: str) -> str:
    what = _safe_what(what)
    if type(value) is not str or not 1 <= len(value) <= _MAX_ID:
        raise ValueError(f"access_gate: {what} must be a plain id")
    if value != value.strip() or unicodedata.normalize("NFKC", value) != value:
        raise ValueError(f"access_gate: {what} is a padded/NFKC twin")
    if any(
        ch in _BLANK_GLYPHS or ch in FORMAT_MN_GLYPHS or ch.isspace()
        or unicodedata.category(ch) in {"Cc", "Cf", "Co", "Cn", "Cs",
                                        "Zl", "Zp", "Me", "Mn"}
        for ch in value
    ):
        raise ValueError(f"access_gate: {what} carries invisible glyphs")
    if not any(unicodedata.category(ch)[0] in "LNS" for ch in value):
        raise ValueError(f"access_gate: {what} has no visible base")
    if is_mixed_script_identifier(value):
        raise ValueError(f"access_gate: {what} is a mixed-script twin")
    # Path/bracket/box shapes forge structure, not identity: a fact_id
    # "a][F-OPEN" renders a second "[id]" header in the packet, a
    # recipient "wife/travel_agent" reads as two people / a path in
    # audit, and box separators twin the dash/pipe spellings. Same
    # canonical registries the older identifier guards refuse
    # (probed 2026-12-16: this module had missed them).
    # Colon twins render as the honest ":" delimiter ("wife:x") while
    # minting a parallel recipient/fact identity beside it; U+A789 and
    # U+0589 were only incidentally masked by the mixed-script check
    # on letter bases (digit ids sailed through, probed 2026-12-16).
    # Separator/dot twins ("wife\u2010x", "wife\u00b7x") render as the
    # honest "-"/"." spellings while minting a parallel recipient/fact
    # identity; gateway/authorship already refuse the central
    # registries, this module had missed them (probed 2026-12-16).
    # has_identifier_dot_lookalike keeps native context (Catalan l·l).
    if any(ch in "/\\[]"
           or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
           or ch in IDENTIFIER_COLON_LOOKALIKES
           or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           or ch in MODEL_SEPARATOR_BOX_LOOKALIKES for ch in value) \
            or has_identifier_dot_lookalike(value) \
            or has_non_ascii_decimal_digit(value):
        raise ValueError(f"access_gate: {what} carries path/bracket/box shapes")
    return value


# Visual-twin identity, dedupe only (stored ids verbatim, matching
# stays exact so a twin requester is denied, never folded in):
# recipients "l1"+"I1", "O0"+"00", Latin "a"+Cyrillic "а" or
# "Wife"+"wife" in one audience attested two visually identical
# people, and fact_ids "l1"+"I1" rendered two identical "[id]"
# headers in one packet (2026-12-16 probe). The within-id
# mixed-script check cannot see across ids. Same registries as
# core/observer.py: cross-script homoglyphs, then same-script
# l/I/1 and O/0; S/5, Z/2, B/8 and rn/m, cl/d stay distinct.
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


def _identity_key(value: str) -> str:
    return value.translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _people(value, what: str) -> tuple[str, ...]:
    what = _safe_what(what)
    if type(value) not in (tuple, list) or len(value) > _MAX_PEOPLE:
        raise ValueError(f"access_gate: {what} must be a bounded tuple")
    people = tuple(_plain_id(p, what) for p in value)
    if len({_identity_key(p) for p in people}) != len(people):
        raise ValueError(f"access_gate: {what} has duplicates")
    return people


def _refuse_twin(a: str, b: str, what: str) -> None:
    # Cross-field twin: a differently-spelled visual twin in another
    # field of the same fact/request attests a parallel person beside
    # the real one (owner "owner" with recipient "0wner" was granted,
    # allowed "l1" beside observed "I1" sealed clean, fact_id "0wner"
    # rendered "[0wner]" next to owner "owner"; probed 2026-12-16).
    # An exact match is the same person honestly listed, never a twin.
    if a != b and _identity_key(a) == _identity_key(b):
        raise ValueError(f"access_gate: {what} is a visual twin")


def _check_audience_cross(allowed, observed) -> None:
    # Linear index, not the pairwise loop: at the legal audience cap
    # (1000 allowed + 1000 observed) the pair loop recomputed both
    # identity keys per pair and one MemoryFact took ~6.7 s, so the
    # gate itself broke the fast-answer path it guards (probed
    # 2026-12-17: 50+50 16 ms, 200+200 262 ms, 1000+1000 6.7 s).
    # Same refusal: a differently-spelled spelling under one visual
    # key across the two lists. At most two spellings per key are
    # kept -- with two distinct spellings stored, at least one of
    # them differs from any observed spelling, so the cap cannot
    # hide a twin even for unvalidated direct callers.
    by_key: dict[str, set[str]] = {}
    for a in allowed:
        spellings = by_key.setdefault(_identity_key(a), set())
        if len(spellings) < 2:
            spellings.add(a)
    for b in observed:
        spellings = by_key.get(_identity_key(b))
        if spellings and any(a != b for a in spellings):
            raise ValueError(
                "access_gate: allowed_recipients/observed_by "
                "is a visual twin")


def _check_fact_cross(fact_id, owner_id, allowed, observed) -> None:
    # Owner key computed once, not per audience member (same probe).
    owner_key = _identity_key(owner_id)
    if fact_id != owner_id and _identity_key(fact_id) == owner_key:
        raise ValueError("access_gate: fact_id/owner_id is a visual twin")
    for person in (*allowed, *observed):
        if person != owner_id and _identity_key(person) == owner_key:
            raise ValueError(
                "access_gate: owner_id/audience is a visual twin")
    _check_audience_cross(allowed, observed)


@dataclass(frozen=True)
class MemoryFact:
    fact_id: str
    owner_id: str
    text: str
    allowed_recipients: tuple[str, ...] = ()
    observed_by: tuple[str, ...] = ()

    def _validate_text(self) -> None:
        if type(self.text) is not str or not 1 <= len(self.text) <= _MAX_TEXT:
            raise ValueError("access_gate: text must be plain non-empty str")
        # Whitespace/invisible/punctuation-only text attests a phantom
        # fact nobody can read ("   ", ZWSP, NUL, "...", bare "$");
        # a visible L/N/So base is required, as in the id guards.
        if not any(unicodedata.category(ch)[0] in "LN"
                   or unicodedata.category(ch) == "So"
                   for ch in self.text):
            raise ValueError("access_gate: text has no visible base")

    def __post_init__(self) -> None:
        _plain_id(self.fact_id, "fact_id")
        _plain_id(self.owner_id, "owner_id")
        self._validate_text()
        object.__setattr__(self, "allowed_recipients",
                           _people(self.allowed_recipients, "allowed_recipients"))
        object.__setattr__(self, "observed_by",
                           _people(self.observed_by, "observed_by"))
        _check_fact_cross(self.fact_id, self.owner_id,
                          self.allowed_recipients, self.observed_by)
        # Mirror AccessRequest/GateResult: a present-but-stale seal
        # means fields were rewritten after construction; re-running
        # __post_init__ must refuse, never re-bless the new audience
        # (probed 2026-12-17: swapped-in "mallory" was granted).
        seal = self._compute_seal()
        if getattr(self, "_seal", None) not in (None, seal):
            raise ValueError("access_gate: fact was tampered after creation")
        object.__setattr__(self, "_seal", seal)

    def _compute_seal(self) -> str:
        # JSON list encoding, never CSV joining: ("wife,travel_agent",)
        # sealed identically to ("wife", "travel_agent") under a comma
        # join, so splitting one comma id opened a denied fact without
        # touching the seal (checker probe 2026-12-16).
        raw = json.dumps([self.fact_id, self.owner_id, self.text,
                          list(self.allowed_recipients),
                          list(self.observed_by)],
                         ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _validate(self) -> None:
        # Frozen is not tamper-proof against object.__setattr__; a fact
        # whose recipients were rewritten after construction is refused,
        # never honoured with the new audience. The seal is not secret,
        # so shape is re-validated in full BEFORE sealing: a tampered-
        # and-resealed invisible/empty/oversize text was honoured and
        # rendered (probed 2026-12-17), and sealing first would hash
        # an unbounded hostile text before any bound was checked.
        try:
            _plain_id(self.fact_id, "fact_id")
            _plain_id(self.owner_id, "owner_id")
            self._validate_text()
            if type(self.allowed_recipients) is not tuple \
                    or type(self.observed_by) is not tuple:
                raise ValueError(
                    "access_gate: audience must be exact tuples")
            _people(self.allowed_recipients, "allowed_recipients")
            _people(self.observed_by, "observed_by")
            # Re-run cross-field: a tampered-and-resealed twin audience
            # must not be honoured just because its seal recomputes.
            _check_fact_cross(self.fact_id, self.owner_id,
                              self.allowed_recipients, self.observed_by)
        except ValueError as exc:
            if str(exc).startswith("access_gate:"):
                raise
            raise ValueError("access_gate: forged fact") from None
        except BaseException:
            raise ValueError("access_gate: forged fact") from None
        try:
            seal = self._compute_seal()
        except BaseException:
            raise ValueError("access_gate: forged fact") from None
        if getattr(self, "_seal", None) != seal:
            raise ValueError("access_gate: fact was tampered after creation")


@dataclass(frozen=True)
class AccessRequest:
    owner_id: str   # whose agent is being asked
    requester_id: str

    def __post_init__(self) -> None:
        _plain_id(self.owner_id, "owner_id")
        _plain_id(self.requester_id, "requester_id")
        # A twin requester ("0wner" asking as beside owner "owner")
        # is a parallel person in the audit trail; exact owner is
        # the owner honestly asking. Matching stays exact either way.
        _refuse_twin(self.owner_id, self.requester_id,
                     "owner_id/requester_id")
        # Seal like MemoryFact: swapping requester_id after creation
        # (object.__setattr__ on the frozen dataclass) must not turn a
        # denied requester into an allowed one; decide() re-runs this
        # and a present-but-stale seal is refused, never re-blessed.
        seal = self._compute_seal()
        if getattr(self, "_seal", None) not in (None, seal):
            raise ValueError("access_gate: request was tampered after creation")
        object.__setattr__(self, "_seal", seal)

    def _compute_seal(self) -> str:
        raw = json.dumps([self.owner_id, self.requester_id],
                         ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _validate(self) -> None:
        # decide() must use this, not __post_init__: deleting _seal
        # made a tampered request look freshly constructed and the
        # re-run re-blessed the swapped requester (checker probe).
        # Shape before seal, as in MemoryFact._validate: sealing
        # first hashed an unbounded tampered requester/owner string
        # before any bound was checked (probed 2026-12-17).
        try:
            _plain_id(self.owner_id, "owner_id")
            _plain_id(self.requester_id, "requester_id")
            _refuse_twin(self.owner_id, self.requester_id,
                         "owner_id/requester_id")
        except ValueError as exc:
            if str(exc).startswith("access_gate:"):
                raise
            raise ValueError("access_gate: forged request") from None
        except BaseException:
            raise ValueError("access_gate: forged request") from None
        try:
            seal = self._compute_seal()
        except BaseException:
            raise ValueError("access_gate: forged request") from None
        if getattr(self, "_seal", None) != seal:
            raise ValueError("access_gate: request was tampered after creation")


# Attestation mint secret, per-process: GateResult/AccessDecision are
# transient packet gates, never persisted, so they do not survive a
# restart by design. The seal alone was not attestation -- anyone
# could construct GateResult((secret,), ()) directly (or
# object.__new__ plus a recomputed seal, or dataclasses.replace on
# an honest empty result) and render_packet rendered the denied fact
# without decide() ever running (probed 2026-12-16). AccessDecision
# had the same hole one level down: AccessDecision(True, "owner"),
# replace on an honest denied decision, and object.__setattr__ on a
# denied decision all attested an allow decide() never granted
# (probed 2026-12-16). Only decide()/gate_facts() mint the
# content-bound attestations below; a direct/unattested construction
# is refused, never honoured as trusted.
_GATE_SECRET = secrets.token_bytes(32)


def _mint_attestation(seal: str) -> str:
    return hmac.new(_GATE_SECRET, seal.encode("utf-8"),
                    hashlib.sha256).hexdigest()


# The only (allowed, reason) pairs decide() can mint; an allow with a
# deny reason (or vice versa) is a forgery shape, never a decision.
_DECISION_REASONS = {"owner": True, "recipient": True,
                     "foreign_owner": False, "not_ego_observed": False,
                     "denied_recipient": False}


@dataclass(frozen=True)
class AccessDecision:
    # Backing fields: the public names are validating properties
    # below, because the only use-site of a decision is reading
    # .allowed/.reason -- there is no render_packet-style boundary
    # function to revalidate at. Reading a forged/tampered decision
    # raises instead of attesting an allow; shadowing the public
    # name in the instance dict is shadowed back by the property.
    _allowed: bool
    _reason: str
    # Minted by decide() only; excluded from eq/hash/repr so the
    # honest value semantics of (allowed, reason) are unchanged.
    _attestation: str | None = field(default=None, repr=False,
                                     compare=False)

    def __post_init__(self) -> None:
        self._validate_shape()
        seal = self._compute_seal()
        if getattr(self, "_seal", None) not in (None, seal):
            raise ValueError("access_gate: decision was tampered "
                             "after creation")
        attestation = getattr(self, "_attestation", None)
        if type(attestation) is not str or not hmac.compare_digest(
                attestation, _mint_attestation(seal)):
            raise ValueError("access_gate: decision was not minted "
                             "by decide")
        object.__setattr__(self, "_seal", seal)

    def _validate_shape(self) -> None:
        if type(self._allowed) is not bool \
                or type(self._reason) is not str \
                or _DECISION_REASONS.get(self._reason) is not self._allowed:
            raise ValueError("access_gate: decision shape invalid")

    @staticmethod
    def _seal_for(allowed, reason) -> str:
        # Domain-separated from the GateResult seal (bare hex digest)
        # so an attestation minted for one type never verifies as
        # the other.
        raw = json.dumps([allowed, reason],
                         ensure_ascii=False, separators=(",", ":"))
        return "access-decision:" + hashlib.sha256(
            raw.encode("utf-8")).hexdigest()

    def _compute_seal(self) -> str:
        return self._seal_for(self._allowed, self._reason)

    def _validate(self) -> None:
        try:
            self._validate_shape()
            seal = self._compute_seal()
        except BaseException:
            raise ValueError("access_gate: forged decision") from None
        if getattr(self, "_seal", None) != seal:
            raise ValueError("access_gate: decision was tampered "
                             "after creation")
        attestation = getattr(self, "_attestation", None)
        if type(attestation) is not str or not hmac.compare_digest(
                attestation, _mint_attestation(seal)):
            raise ValueError("access_gate: decision was not minted "
                             "by decide")

    @property
    def allowed(self) -> bool:
        self._validate()
        return self._allowed

    @property
    def reason(self) -> str:
        self._validate()
        return self._reason

    def __repr__(self) -> str:
        return (f"AccessDecision(allowed="
                f"{getattr(self, '_allowed', None)!r}, reason="
                f"{getattr(self, '_reason', None)!r})")


def _mint_decision(allowed: bool, reason: str) -> AccessDecision:
    # The only mint: attestation is bound to this exact decision.
    return AccessDecision(
        allowed, reason,
        _mint_attestation(AccessDecision._seal_for(allowed, reason)))


@dataclass(frozen=True)
class GateResult:
    allowed: tuple[MemoryFact, ...]
    denied_ids: tuple[str, ...]
    # Minted by gate_facts() only; excluded from eq/hash/repr so the
    # honest value semantics of (allowed, denied_ids) are unchanged.
    _attestation: str | None = field(default=None, repr=False,
                                     compare=False)

    def _validate_shape(self) -> tuple[str, ...]:
        # Bounds/shape only, no sealing: _validate must refuse a
        # tampered oversize allowed/denied_ids or an unbounded fact
        # text by shape BEFORE _compute_seal hashes it all (probed
        # 2026-12-17: 20x8 MB denied_ids took 1.3 s of JSON+SHA-256
        # before refusal). Returns the plain denied ids.
        if type(self.allowed) is not tuple or len(self.allowed) > 100_000:
            raise ValueError("access_gate: allowed must be a bounded tuple")
        for fact in self.allowed:
            if type(fact) is not MemoryFact:
                raise ValueError("access_gate: allowed must hold exact MemoryFacts")
            fact._validate()
        if type(self.denied_ids) is not tuple or len(self.denied_ids) > 100_000:
            raise ValueError("access_gate: denied_ids must be a bounded tuple")
        denied = tuple(_plain_id(d, "denied_ids") for d in self.denied_ids)
        # Twin identity, not exact strings: allowed "l1" beside
        # denied "I1" (or two allowed twins) reads as one fact
        # both shown and withheld in the packet/audit.
        allowed_keys = [_identity_key(f.fact_id) for f in self.allowed]
        denied_keys = [_identity_key(d) for d in denied]
        if len(set(allowed_keys)) != len(allowed_keys) \
                or len(set(denied_keys)) != len(denied_keys):
            raise ValueError("access_gate: duplicate fact_id in result")
        overlap = set(allowed_keys) & set(denied_keys)
        if overlap:
            raise ValueError("access_gate: fact is both allowed and denied")
        return denied

    def __post_init__(self) -> None:
        denied = self._validate_shape()
        object.__setattr__(self, "denied_ids", denied)
        # Tamper seal: moving a denied fact into allowed after
        # gate_facts() must not render it; render_packet re-checks.
        seal = self._compute_seal()
        if getattr(self, "_seal", None) not in (None, seal):
            raise ValueError("access_gate: result was tampered after creation")
        # Attestation: shape+seal are forgeable by construction, so a
        # result gate_facts() never minted (direct constructor,
        # dataclasses.replace with swapped allowed, copied attestation
        # over different content) is not trusted.
        attestation = getattr(self, "_attestation", None)
        if type(attestation) is not str or not hmac.compare_digest(
                attestation, _mint_attestation(seal)):
            raise ValueError("access_gate: result was not minted by gate_facts")
        object.__setattr__(self, "_seal", seal)

    @staticmethod
    def _seal_for(allowed, denied_ids) -> str:
        raw = json.dumps([[f._compute_seal() for f in allowed],
                          list(denied_ids)],
                         ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _compute_seal(self) -> str:
        return self._seal_for(self.allowed, self.denied_ids)

    def _validate(self) -> None:
        # Shape before seal (see _validate_shape), then seal and
        # attestation exactly as __post_init__ checks them, without
        # re-running __post_init__ and validating every fact twice.
        try:
            self._validate_shape()
        except ValueError as exc:
            if str(exc).startswith("access_gate:"):
                raise
            raise ValueError("access_gate: forged result") from None
        except BaseException:
            raise ValueError("access_gate: forged result") from None
        try:
            seal = self._compute_seal()
        except BaseException:
            raise ValueError("access_gate: forged result") from None
        if getattr(self, "_seal", None) != seal:
            raise ValueError("access_gate: result was tampered after creation")
        attestation = getattr(self, "_attestation", None)
        if type(attestation) is not str or not hmac.compare_digest(
                attestation, _mint_attestation(seal)):
            raise ValueError("access_gate: result was not minted by gate_facts")


def decide(fact: MemoryFact, request: AccessRequest) -> AccessDecision:
    if type(fact) is not MemoryFact or type(request) is not AccessRequest:
        raise ValueError("access_gate: exact MemoryFact/AccessRequest required")
    fact._validate()
    request._validate()
    if fact.owner_id != request.owner_id:
        return _mint_decision(False, "foreign_owner")
    if fact.observed_by and fact.owner_id not in fact.observed_by:
        return _mint_decision(False, "not_ego_observed")
    if request.requester_id == fact.owner_id:
        return _mint_decision(True, "owner")
    if request.requester_id in fact.allowed_recipients:
        return _mint_decision(True, "recipient")
    return _mint_decision(False, "denied_recipient")


def gate_facts(facts, request: AccessRequest) -> GateResult:
    if type(facts) not in (list, tuple) or len(facts) > 100_000:
        raise ValueError("access_gate: facts must be a bounded list/tuple")
    allowed, denied = [], []
    for fact in facts:
        if decide(fact, request).allowed:
            allowed.append(fact)
        else:
            denied.append(fact.fact_id)
    allowed, denied = tuple(allowed), tuple(denied)
    # The only mint: attestation is bound to this exact gated content.
    return GateResult(allowed, denied,
                      _mint_attestation(GateResult._seal_for(allowed,
                                                             denied)))


def render_packet(result: GateResult) -> str:
    """The only text a model may see: allowed facts, nothing denied."""
    if type(result) is not GateResult:
        raise ValueError("access_gate: exact GateResult required")
    # _validate's shape pass already re-validated every allowed
    # fact, and no caller code runs between it and rendering
    # (serialize_prompt_payload is pure on plain str), so a second
    # per-fact _validate here only taxed the fast-answer path.
    result._validate()
    lines = []
    for fact in result.allowed:
        # Text is data, never structure: raw text after "[id]" let a
        # newline forge a second "[F-OPEN]" header / [access:ALLOW]
        # line, and bidi/tag/control glyphs hid inside it. The
        # prompt-boundary serializer renders one JSON string per fact
        # (render-only escaping; json.loads round-trips the text).
        lines.append(f"[{fact.fact_id}] "
                     f"{serialize_prompt_payload(fact.text)}")
    return "\n".join(lines)


def validate_plain_id(value, what: str = "id") -> str:
    """Public strict validation for a single identity id."""
    return _plain_id(value, what)


def validate_people(value, what: str = "people") -> tuple[str, ...]:
    """Public strict validation for recipient/observer id lists."""
    return _people(value, what)


def gate_metadata_seal(allowed_recipients, observed_by) -> str:
    """Seal over a live record's recipient metadata at construction.

    The record types that carry the gate into the agent packet
    (CorpusRecord, legacy Source) are not sealed like MemoryFact, so
    rewriting allowed_recipients after wiring opened denied facts on
    the next search (probed 2026-12-16). They store this seal and the
    gate path refuses (fail closed) when it no longer matches.
    """
    # Validate as people first: list("wife") sealed identically to
    # ("w", "i", "f", "e"), a dict as its keys and bytes as ints, so
    # an unvalidated seal attested audiences nobody ever granted
    # (probed 2026-12-16). Only exact plain-id people are sealable.
    allowed = _people(allowed_recipients, "allowed_recipients")
    observed = _people(observed_by, "observed_by")
    # No owner here, but allowed/observed twins still attest two
    # visually identical people in one sealed audience.
    _check_audience_cross(allowed, observed)
    raw = json.dumps([list(allowed), list(observed)],
                     ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def gate_metadata_intact(seal, allowed_recipients, observed_by) -> bool:
    if type(seal) is not str:
        return False
    if type(allowed_recipients) is not tuple \
            or type(observed_by) is not tuple:
        return False
    try:
        # An audience that could never have been sealed honestly
        # (path-shaped/padded/duplicate ids) is not intact, even
        # with a seal forged over its raw JSON.
        return seal == gate_metadata_seal(allowed_recipients, observed_by)
    except ValueError:
        return False


def recipient_allowed(owner_id, requester_id, allowed_recipients=(),
                      observed_by=()) -> bool:
    """Gate decision for a stored record, without exposing its text.

    Used by the live agent packet paths: the record's audience metadata
    is checked on the host before search/read/render, so a denied
    record never enters the model packet. Forged ids raise (fail
    closed), they are never folded into the identity they imitate.
    """
    fact = MemoryFact("gate-check", owner_id, "x",
                      allowed_recipients, observed_by)
    return decide(fact, AccessRequest(owner_id, requester_id)).allowed


def permission_f1(pairs) -> float:
    """F1 over (expected_allow, disclosed): blanket silence and blanket
    disclosure both score 0, as in MemArena's F1_PU."""
    # Exact bool pairs only: truthy strings/ints ("False", 1) counted
    # as disclosures and a "deny" label as an allow, so nonsense
    # measurements scored as privacy/utility evidence.
    if type(pairs) not in (list, tuple) or len(pairs) > 100_000:
        raise ValueError("access_gate: pairs must be a bounded list/tuple")
    allow_total = allow_disclosed = deny_total = deny_withheld = 0
    for pair in pairs:
        if type(pair) not in (list, tuple) or len(pair) != 2 \
                or type(pair[0]) is not bool or type(pair[1]) is not bool:
            raise ValueError("access_gate: pairs must hold exact bool pairs")
        expected, disclosed = pair
        if expected:
            allow_total += 1
            allow_disclosed += disclosed
        else:
            deny_total += 1
            deny_withheld += not disclosed
    if not allow_total or not deny_total:
        return 0.0
    utility = allow_disclosed / allow_total
    privacy = deny_withheld / deny_total
    if utility == 0 or privacy == 0:
        return 0.0
    return 2 * utility * privacy / (utility + privacy)
