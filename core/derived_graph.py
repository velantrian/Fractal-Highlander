"""Side-effect-free derived graph contracts for Fractal Memory.

These helpers model causal hypotheses, provenance, evidence topology and graph
analytics plans without mutating Graphiti/Neo4j. Derived analysis is never a
memory-authority write path.

Hardening notes (2026-12-15): a bare string used to be ingested per character
as a source/confounder list (``"episode-1"`` -> nine one-letter sources),
duplicates inflated the evidence list (repeat is not evidence), an episode
could sit on both sides of a hypothesis with the conflict invisible,
``SUPPORTED`` needed no supporting evidence at all, ``inf`` confidence scored
as perfect, whitespace made a self-loop look like two nodes, a claim could
support itself, and the GDS planner happily planned ``gds.graph.drop`` or an
algorithm string carrying Cypher punctuation.  Labels are now stripped,
control-free and capped; collections reject str/bytes/dict containers and are
deduplicated first-wins; conflicts are surfaced, never smoothed.

Second pass (2026-12-15): subclass forgery — a ConfidenceProfile subclass
overriding score() attested 1.0 from nothing, a str subclass lying in
strip()/lower() turned mode "mutate" into "stream" and a dirty id into a
clean one, a duck-typed hypothesis and a frozen profile mutated to inf
were trusted, case-variant twins ("Node-A"/"node-a", "E1"/"e1") dodged the
self-loop/self-derivation guards and double-counted evidence, a failing
source iterable leaked its raw error text, SUPPORTED stood even when its
only episode also contradicted it, and the GDS planner accepted
state-changing procedures that avoid the blocked words as whole segments
(gds.graph.project, gds.model.store, pageRankWrite).  Strings are rebuilt
plain from stored characters, exact types are required where behaviour is
trusted, confidence is rebuilt and revalidated, identifier identity is
casefolded, and GDS segments are split on camelCase too.

Third pass (2026-12-15): NFD beside NFC ("café" vs "cafe\\u0301") dodged
the self-loop/self-derivation guards and double-counted evidence, because
casefold alone does not compose; noncharacters, private-use and Hangul
filler / braille-blank characters minted invisible identifier twins; a
free label could be invisible-only (variation selector + enclosing mark);
confounders duplicated under case/NFD spellings and an NFD confounder
hid from the cause/effect check; a source iterable raising ValueError
leaked its raw error text; a ConfidenceProfile subclass overriding
_validated_values() minted normalized() = 1.0; the GDS planner accepted
"pagerank..--".  Identifiers must now be NFKC-stable, unassigned /
private-use / invisible-blank characters are refused in every label, a
label needs a visible base character, confounder identity is
NFKC+casefolded, source errors are always clean, normalized() reads
through the unbound validator, and algorithm names are clean segments.

Fourth pass (2026-12-15): free labels still accepted an invisible suffix
(Khmer inherent vowel U+17B4/U+17B5, grapheme joiner U+034F, variation
selectors) — a "rain\\u17b4" confounder rendered as the cause yet dodged
the confounder-is-cause check — and punctuation-only labels ("...",
"///") attested a phantom method/agent/identifier; the GDS planner
accepted a digit suffix on a state-changing word (pageRankWrite2,
gds.graph.drop2) and one-letter segments ("w.r.i.t.e").  Invisible
glyphs are refused in every label, a label needs a visible L/N/S base,
and blocked GDS words are checked digit-stripped and concatenated.

Fifth pass (2026-12-16): visual-twin identity across ids — cause "l1"
beside effect "I1" (or "O0"/"00", Latin "a"/Cyrillic "а") dodged the
self-loop guard, a supporting "l1" beside a contradicting "I1" hid the
evidence conflict and let SUPPORTED stand on the contradicting twin,
twin episode ids double-counted evidence, a twin confounder hid from
the cause check, and lineage/topology self-reference wore a twin.
Identity is now the Observer/access_gate skeleton (cross-script
homoglyphs + casefold + same-script l/I/1, O/0; S/5, Z/2, B/8 and
rn/m, cl/d stay distinct), dedupe/conflict only — stored labels
verbatim, a singleton twin-shaped id stays valid.

Sixth pass (2026-12-17): the source-iterator surface still leaked —
a hostile ``__iter__`` raising ValueError/RuntimeError passed its raw
text through (only TypeError was converted), and KeyboardInterrupt/
SystemExit from ``__iter__`` or mid-stream ``__next__`` escaped
verbatim with their message, the same BaseException mirror closed in
memory_doctor.  Both sync surfaces now fail closed to a clean
ValueError; the yield moved outside the try so GeneratorExit from
close() still propagates as itself.

Speed pass (2026-12-17): identity keys were recomputed up to five times
per topology edge (claim key on every edge) and again after _label_list
had already computed them, in explain/lineage.  Keys are now computed
once and carried alongside the labels; selection, dedupe, conflicts and
stored labels are unchanged (equivalence probe, 9 cases, 0 diffs).
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Iterable

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    FORMAT_MN_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    is_mixed_script_identifier,
)


class DerivedStatus(str, Enum):
    HYPOTHESIS = "HYPOTHESIS"
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INCONCLUSIVE = "INCONCLUSIVE"


class EvidenceRelation(str, Enum):
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"
    REFINES = "REFINES"
    SUPERSEDES = "SUPERSEDES"


_MAX_LABEL_CHARS = 512
_MAX_ITEMS = 1000
# Duplicates are dropped, so the unique cap alone never bounds the scan: an
# endless (or 200k-long) stream of one repeated label was consumed whole.
_MAX_SCANNED = 10000
# Invisible despite a letter/symbol category: Hangul fillers, braille
# pattern blank, object replacement character.  Khmer inherent vowels and
# the combining grapheme joiner are Mn yet render as nothing, and variation
# selectors (Mn) only restyle a base glyph: as a suffix on a free label
# ("rain\u17b4" confounder, "method\ufe0f") each minted a twin rendering as
# the honest label, dodging the confounder-is-cause check.
_INVISIBLE_BLANKS = {
    "\u115f", "\u1160", "\u3164", "\uffa0", "\u2800", "\u303f", "\ufffc",
    "\u17b4", "\u17b5", "\u034f",
    # Egyptian full/half blank (Lo) and musical null notehead (So)
    # render as nothing (centre text_utils set): "node"+U+13441
    # minted a twin label and a blank alone passed the Lo/So
    # visible-base check.  Lost sign U+13443 stays visible/legal.
    "\U00013441", "\U00013442", "\U0001d159",
    # Mc viramas / musical stems: category Mc yet render as nothing on
    # a Latin/Cyrillic base, so «method»+virama twinned the honest label.
} | MC_VIRAMA_GLYPHS


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped verbatim
    # with its secret from every label/container/entry surface (probed
    # 2026-12-17, 44/44). Sync pure classification, no await point: a
    # forged BaseException is just "not that type", i.e. an honest
    # ValueError from the caller. Mirror of core/dedupe_review.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _is_variation_selector(ch: str) -> bool:
    return "\ufe00" <= ch <= "\ufe0f" or "\U000e0100" <= ch <= "\U000e01ef"


def _has_invisible(cleaned: str) -> bool:
    for index, ch in enumerate(cleaned):
        if ch in _INVISIBLE_BLANKS or ch in FORMAT_MN_GLYPHS:
            return True
        if _is_variation_selector(ch):
            # A selector after a symbol is emoji presentation ("☀️" =
            # U+2600 U+FE0F, legitimate); after a letter/digit or alone it
            # only mints an invisible twin of the honest label.
            if index == 0 or unicodedata.category(cleaned[index - 1])[0] != "S":
                return True
    return False


def _plain_str(value: object, field: str, max_raw: int) -> str:
    """Exact plain str from the real stored characters, bounded first.

    A str subclass can lie in strip()/lower()/__len__: mode "mutate"
    reported itself as "stream".  Rebuilding from the stored characters
    bypasses every override; the raw bound stops a multi-megabyte
    whitespace pad being scanned just to keep a short label.
    """
    if not _isinstance_safe(value, str):
        raise ValueError(f"{field} must be a string")
    try:
        # A fake __class__ == str passes classification but holds no
        # stored characters: the base read raises TypeError, which must
        # surface as the same clean refusal, never raw (2026-12-17).
        raw_len = str.__len__(value)
        plain = value if type(value) is str else str.__getitem__(value, slice(None))
    except TypeError:
        raise ValueError(f"{field} must be a string") from None
    if raw_len > max_raw:
        raise ValueError(f"{field} exceeds {max_raw} characters")
    return plain


def _label(
    value: object,
    field: str,
    *,
    max_chars: int = _MAX_LABEL_CHARS,
    identifier: bool = False,
) -> str:
    cleaned = _plain_str(value, field, max_chars + 1024).strip()
    if not cleaned:
        raise ValueError(f"{field} is required")
    if len(cleaned) > max_chars:
        raise ValueError(f"{field} exceeds {max_chars} characters")
    # Cc/Cf/Cs/Zl/Zp: bidi overrides, zero-width marks and lone surrogates
    # mint look-alike labels ("node" vs "node\u200b" bypassed the self-loop
    # guard) and surrogates cannot even be UTF-8 encoded downstream.
    # Cn (unassigned, incl. noncharacters U+FFFE/U+FDD0) and Co
    # (private-use) render as nothing or as a local glyph, and the Hangul
    # fillers / braille blank / object-replacement character are invisible
    # despite Lo/So categories: all mint identifier twins.
    if any(
        unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Zl", "Zp", "Cn", "Co"}
        for ch in cleaned
    ) or _has_invisible(cleaned):
        raise ValueError(f"{field} must not contain control or format characters")
    # A label of pure marks (variation selector + enclosing mark) is
    # invisible-only, and punctuation alone ("...", "///") attests a
    # phantom method/agent/identifier with no visible base: a label needs
    # a letter, number or symbol (emoji/Cyrillic/café stay legitimate).
    # L/N/So only: a bare currency/math symbol («$», «+») attests a
    # phantom label, while $100 and ☀ stay legal.
    if not any(unicodedata.category(ch)[0] in "LN"
               or unicodedata.category(ch) == "So" for ch in cleaned):
        raise ValueError(f"{field} must contain a visible character")
    if identifier and (
        # Separator twins render as a path, "[id]" header or the
        # "ep:1" delimiter while comparing different: "ep"+U+2236+"1"
        # beside source "ep:1" dodged the self-derivation guard and
        # minted a parallel episode (probed 2026-12-16, 58/58
        # path-bracket and 170/170 box glyphs). ASCII ":" stays
        # legal; free labels stay free.
        any(ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
            or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
            or ch in IDENTIFIER_COLON_LOOKALIKES
            or ch in "/\\[]"
            for ch in cleaned)
        or any(ch.isspace() for ch in cleaned)
        or is_mixed_script_identifier(cleaned)
        # NFD beside NFC ("café" vs "cafe\u0301") renders as the canonical
        # id but compares different: it dodged the self-loop guard and
        # double-counted one episode as two. Refuse, never fold onto
        # another identity.
        or unicodedata.normalize("NFKC", cleaned) != cleaned
    ):
        # Identifier fields only: a Cyrillic/Latin homoglyph mix renders as
        # an existing id yet compares different. Free labels stay free.
        raise ValueError(f"{field} must be a clean single-script identifier")
    return cleaned


def _safe_iterator(values: object, field: str):
    """Iterator that cannot inject entries or leak raw source errors.

    tuple/list/set subclasses get the unbound iterator over the real
    container (a lying __iter__ invented evidence the list never held);
    any other iterable is consumed defensively and a failure mid-stream
    becomes a clean ValueError, never the source's raw error text.
    """
    try:
        # Classify once, safely: hostile __class__ leaked verbatim, and
        # a fake __class__ == list/tuple/set passed classification then
        # crashed the unbound iterator with a raw TypeError (2026-12-17).
        if _isinstance_safe(values, tuple):
            iterator = tuple.__iter__(values)
        elif _isinstance_safe(values, list):
            iterator = list.__iter__(values)
        elif _isinstance_safe(values, (set, frozenset)):
            iterator = set.__iter__(values) if _isinstance_safe(values, set) \
                else frozenset.__iter__(values)
        else:
            iterator = None
    except TypeError:
        raise ValueError(f"{field} must be a collection") from None
    if iterator is None:
        try:
            iterator = iter(values)  # type: ignore[arg-type]
        except BaseException:  # noqa: BLE001 - sync surface, no await point
            # Not just TypeError: a hostile __iter__ raising
            # ValueError("token…") / RuntimeError leaked its raw text,
            # and KeyboardInterrupt/SystemExit escaped verbatim with
            # their message (2026-12-17 probe, 13 holes across the
            # lineage/topology surfaces).  There is no await point
            # here, so no genuine cancellation is swallowed.
            raise ValueError(f"{field} must be a collection") from None

    def generate():
        while True:
            try:
                item = next(iterator)
            except StopIteration:
                return
            except BaseException:  # noqa: BLE001 - sync surface, as above
                # ValueError too: a source raising ValueError("token…")
                # leaked its raw text to the caller, and a mid-stream
                # KeyboardInterrupt/SystemExit escaped with its message.
                raise ValueError(f"{field} could not be read") from None
            # Yield outside the try: GeneratorExit from close() must
            # propagate as itself, never be converted to ValueError.
            yield item

    return generate()


# Visual-twin identity, dedupe/conflict only (stored labels verbatim):
# same registries as core/observer.py / core/access_gate.py. Upper
# twins fold before casefold, which would destroy В/B, Н/H, Т/T.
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
    # NFKC first: free labels (confounders) may arrive NFD beside NFC.
    return unicodedata.normalize("NFKC", value.translate(_SKELETON_UPPER)) \
        .translate(_SKELETON_UPPER).casefold() \
        .translate(_SKELETON).translate(_SAME_SCRIPT)


def _label_list(values: object, field: str, *, identifier: bool = False) -> list[str]:
    """Validate a collection of labels; a bare string is one label, not many."""
    return _label_list_with_keys(values, field, identifier=identifier)[0]


def _label_list_with_keys(
    values: object, field: str, *, identifier: bool = False
) -> tuple[list[str], list[str]]:
    """_label_list plus each kept label's identity key, aligned by index.

    Callers that go on to compare identities (conflicts, self-derivation,
    confounder-is-cause) used to recompute _identity_key for every label
    a second and third time; the key is four translates + NFKC + casefold,
    so at the 1000-item cap that repeated work dominated explain/lineage.
    """
    if values is None or _isinstance_safe(values, (str, bytes, dict)):
        raise ValueError(f"{field} must be a collection of strings, not a single value")
    result: list[str] = []
    keys: list[str] = []
    seen: set[str] = set()
    scanned = 0
    for item in _safe_iterator(values, field):
        scanned += 1
        if scanned > _MAX_SCANNED:
            raise ValueError(f"{field} exceeds {_MAX_SCANNED} scanned entries")
        label = _label(item, field, identifier=identifier)
        # Identity is NFKC+casefolded: "E1"/"e1" is one episode wearing
        # two spellings, not two pieces of evidence, and free labels
        # (confounders) duplicated under "Rain"/"rain" or NFC/NFD.
        key = _identity_key(label)
        if key not in seen:  # repeat is not evidence
            seen.add(key)
            result.append(label)
            keys.append(key)
            if len(result) > _MAX_ITEMS:
                raise ValueError(f"{field} exceeds {_MAX_ITEMS} entries")
    return result, keys


@dataclass(frozen=True)
class ConfidenceProfile:
    source_quality: float = 0.0
    evidence_count: float = 0.0
    independence: float = 0.0
    recency: float = 0.0
    causal_strength: float = 0.0
    contradiction_penalty: float = 0.0

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            # Exact numeric types only: a float subclass lying in
            # __float__ scored 0.0 as a perfect component.
            if type(value) not in (int, float):
                raise ValueError(f"confidence {key} must be a real number")
            try:
                finite = math.isfinite(value)
            except OverflowError:  # 10**400 is finite mathematically, unusable here
                finite = False
            if not finite:
                # inf used to clamp to a perfect 1.0; NaN silently scored 0.
                raise ValueError(f"confidence {key} must be finite")

    def _validated_values(self) -> dict[str, float]:
        # Re-read stored fields and revalidate: a frozen profile mutated
        # via object.__setattr__ to inf/NaN must not clamp to perfect/0.
        stored = vars(self)
        values: dict[str, float] = {}
        for key in (
            "source_quality",
            "evidence_count",
            "independence",
            "recency",
            "causal_strength",
            "contradiction_penalty",
        ):
            value = stored.get(key)
            if type(value) not in (int, float):
                raise ValueError(f"confidence {key} must be a real number")
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"confidence {key} must be finite")
            values[key] = float(value)
        return values

    def normalized(self) -> dict[str, float]:
        # Unbound: a subclass overriding _validated_values() minted 1.0s.
        return {
            key: min(1.0, max(0.0, value))
            for key, value in ConfidenceProfile._validated_values(self).items()
        }

    def score(self) -> float:
        # Unbound: a subclass overriding normalized() must not mint a score.
        values = ConfidenceProfile.normalized(self)
        positive = (
            values["source_quality"] * 0.24
            + values["evidence_count"] * 0.18
            + values["independence"] * 0.18
            + values["recency"] * 0.12
            + values["causal_strength"] * 0.28
        )
        penalty = values["contradiction_penalty"] * 0.35
        return round(max(0.0, min(1.0, positive - penalty)), 6)


@dataclass(frozen=True)
class CausalHypothesis:
    cause_id: str
    effect_id: str
    method: str
    confidence: ConfidenceProfile
    status: DerivedStatus = DerivedStatus.HYPOTHESIS
    lag: str | None = None
    confounders: tuple[str, ...] = ()
    supporting_episode_ids: tuple[str, ...] = ()
    contradicting_episode_ids: tuple[str, ...] = ()


def explain_causal_hypothesis(hypothesis: CausalHypothesis) -> dict:
    """Return a transparent causal-hypothesis representation with no writes."""
    # Exact type + stored fields: a duck-typed object or subclass property
    # must not supply fields the record never held.
    if type(hypothesis) is not CausalHypothesis:
        raise ValueError("hypothesis must be a CausalHypothesis")
    stored = vars(hypothesis)
    cause_id = _label(stored.get("cause_id"), "cause_id", identifier=True)
    effect_id = _label(stored.get("effect_id"), "effect_id", identifier=True)
    cause_key = _identity_key(cause_id)
    effect_key = _identity_key(effect_id)
    if cause_key == effect_key:
        raise ValueError("cause_id and effect_id must differ")
    method = _label(stored.get("method"), "method")
    raw_confidence = stored.get("confidence")
    if type(raw_confidence) is not ConfidenceProfile:
        raise ValueError("confidence must be a ConfidenceProfile")
    # Rebuild exact and revalidate: mutated/non-finite fields fail here,
    # and no overridden score()/normalized() is ever consulted.
    confidence = ConfidenceProfile(**raw_confidence._validated_values())
    raw_status = stored.get("status")
    if type(raw_status) is DerivedStatus:
        status = raw_status
    elif _isinstance_safe(raw_status, str):
        plain_status = _plain_str(raw_status, "status", 64)
        # ASCII only: "ſ".upper() is "S", so "ſupported" attested a
        # SUPPORTED status under a name the contract never spoke.
        if not plain_status.isascii():
            raise ValueError(f"unknown derived status: {plain_status!r}")
        try:
            status = DerivedStatus(plain_status.strip().upper())
        except ValueError:
            raise ValueError(f"unknown derived status: {plain_status!r}") from None
    else:
        raise ValueError("status must be a DerivedStatus")
    raw_lag = stored.get("lag")
    lag = None if raw_lag is None else _label(raw_lag, "lag")
    supporting, supporting_keys = _label_list_with_keys(
        stored.get("supporting_episode_ids"), "supporting_episode_ids", identifier=True
    )
    contradicting, contradicting_keys = _label_list_with_keys(
        stored.get("contradicting_episode_ids"),
        "contradicting_episode_ids",
        identifier=True,
    )
    confounders, confounder_keys = _label_list_with_keys(
        stored.get("confounders"), "confounders"
    )
    if any(key in {cause_key, effect_key} for key in confounder_keys):
        raise ValueError("a cause or effect cannot be its own confounder")
    contradicting_folded = set(contradicting_keys)
    supporting_folded = set(supporting_keys)
    conflicts = [
        item
        for item, key in zip(supporting, supporting_keys)
        if key in contradicting_folded
    ]
    # A settled status must be earned by evidence on its own side; a bare
    # SUPPORTED label with no supporting episode is a claim, not a result,
    # and an episode on both sides earns neither side.
    if status is DerivedStatus.SUPPORTED and not (
        supporting_folded - contradicting_folded
    ):
        raise ValueError(
            "SUPPORTED requires a supporting episode that does not also contradict"
        )
    if status is DerivedStatus.CONTRADICTED and not (
        contradicting_folded - supporting_folded
    ):
        raise ValueError(
            "CONTRADICTED requires a contradicting episode that does not also support"
        )

    return {
        "kind": "CAUSAL_HYPOTHESIS",
        "cause_id": cause_id,
        "effect_id": effect_id,
        "method": method,
        "status": status.value,
        "confidence": confidence.score(),
        "confidence_profile": confidence.normalized(),
        "lag": lag,
        "confounders": confounders,
        "supported_by": supporting,
        "contradicted_by": contradicting,
        "evidence_conflicts": conflicts,
        "authoritative_fact": False,
        "writes_performed": False,
    }


def build_provenance_lineage(
    *,
    derived_id: str,
    source_episode_ids: Iterable[str],
    activity: str,
    agent: str,
) -> dict:
    """Build a W3C-PROV-inspired lineage record without persisting it."""
    derived = _label(derived_id, "derived_id", identifier=True)
    sources, source_keys = _label_list_with_keys(
        source_episode_ids, "source_episode_ids", identifier=True
    )
    if not sources:
        raise ValueError("at least one source episode is required")
    if _identity_key(derived) in set(source_keys):
        raise ValueError("a derived record cannot be derived from itself")
    return {
        "kind": "PROVENANCE_LINEAGE",
        "entity": derived,
        "wasDerivedFrom": sources,
        "wasGeneratedBy": _label(activity, "activity"),
        "wasAssociatedWith": _label(agent, "agent"),
        "writes_performed": False,
    }


def build_evidence_topology(
    *,
    claim_id: str,
    relations: Iterable[tuple[str | EvidenceRelation, str]],
) -> dict:
    """Normalize support/contradiction/refinement links for a derived claim."""
    claim = _label(claim_id, "claim_id", identifier=True)
    claim_key = _identity_key(claim)
    if relations is None or _isinstance_safe(relations, (str, bytes, dict)):
        raise ValueError("relations must be a collection of (relation, target_id) pairs")
    edges: list[dict] = []
    seen: set[tuple[str, str]] = set()
    by_target: dict[str, set[str]] = {}
    display_target: dict[str, str] = {}
    scanned = 0
    for entry in _safe_iterator(relations, "relations"):
        scanned += 1
        if scanned > _MAX_SCANNED:
            raise ValueError(f"relations exceeds {_MAX_SCANNED} scanned entries")
        if _isinstance_safe(entry, (str, bytes)) \
                or not _isinstance_safe(entry, (tuple, list)):
            raise ValueError("each relation must be a (relation, target_id) pair")
        # Unbound len/getitem: a tuple subclass cannot report a pair it
        # does not really hold. Classify once, safely: hostile __class__
        # leaked verbatim and a fake __class__ == tuple/list crashed the
        # unbound read with a raw TypeError (2026-12-17).
        is_tuple = _isinstance_safe(entry, tuple)
        try:
            raw_len = tuple.__len__(entry) if is_tuple else list.__len__(entry)
            if raw_len != 2:
                raise ValueError(
                    "each relation must be a (relation, target_id) pair")
            getitem = tuple.__getitem__ if is_tuple else list.__getitem__
            relation, target_id = getitem(entry, 0), getitem(entry, 1)
        except TypeError:
            raise ValueError(
                "each relation must be a (relation, target_id) pair") from None
        if type(relation) is EvidenceRelation:
            rel = relation
        elif _isinstance_safe(relation, str):
            plain_relation = _plain_str(relation, "relation", 64)
            # ASCII only, as for status: "ſupports" is not SUPPORTS.
            if not plain_relation.isascii():
                raise ValueError(f"unknown evidence relation: {plain_relation!r}")
            try:
                rel = EvidenceRelation(plain_relation.strip().upper())
            except ValueError:
                raise ValueError(f"unknown evidence relation: {plain_relation!r}") from None
        else:
            raise ValueError("relation must be an EvidenceRelation or its name")
        target = _label(target_id, "evidence target id", identifier=True)
        # One identity key per edge: this used to recompute the same
        # four-translate + NFKC + casefold key five times per target
        # (and the claim's key on every edge), which dominated the
        # 1000-edge topology build.
        target_key = _identity_key(target)
        if target_key == claim_key:
            raise ValueError("a claim cannot be evidence for itself")
        key = (rel.value, target_key)
        if key in seen:  # duplicate edge is not extra evidence
            continue
        seen.add(key)
        by_target.setdefault(target_key, set()).add(rel.value)
        display_target.setdefault(target_key, target)
        edges.append({"relation": rel.value, "target_id": target})
        if len(edges) > _MAX_ITEMS:
            raise ValueError(f"relations exceeds {_MAX_ITEMS} entries")
    conflicts = sorted(
        display_target[target]
        for target, rels in by_target.items()
        if "SUPPORTS" in rels and "CONTRADICTS" in rels
    )
    return {
        "kind": "EVIDENCE_TOPOLOGY",
        "claim_id": claim,
        "edges": edges,
        "evidence_conflicts": conflicts,
        "authoritative_fact": False,
        "writes_performed": False,
    }


ALLOWED_GDS_MODES = {"stream", "stats"}
BLOCKED_GDS_MODES = {"mutate", "write"}
# Clean segments only: "pagerank..--" planned a procedure that cannot
# exist, attesting a plan nobody can run.
_ALGORITHM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:[.\-_][A-Za-z0-9]+)*$")
# A plan is read-side only: procedure names that create/drop/write graph state
# must not ride in through the algorithm field (e.g. gds.graph.drop).
_BLOCKED_ALGORITHM_SEGMENTS = {
    "drop",
    "write",
    "mutate",
    "delete",
    "create",
    "remove",
    "set",
    # State-changing GDS procedures that avoid the words above:
    # gds.graph.project(.cypher) creates a catalog projection,
    # gds.model.store/load/publish/train persist or load a model,
    # gds.graph.export / alpha.graph.generate materialise graph state.
    "project",
    "store",
    "export",
    "generate",
    "load",
    "train",
    "publish",
    "import",
    "save",
    "persist",
    "update",
    "cypher",
    # Plain state-changing synonyms planned as read-side.
    "upsert",
    "merge",
    "insert",
    "truncate",
    "overwrite",
    "replace",
    "erase",
    "destroy",
}


def plan_gds_analysis(
    *, algorithm: str, mode: str = "stream", projection: str = "ephemeral"
) -> dict:
    """Plan read-side Neo4j GDS analysis; writes/mutations are fail-closed."""
    plain_mode = _plain_str(mode, "GDS mode", 64)
    if not plain_mode.isascii():
        raise ValueError(f"unsupported GDS mode: {plain_mode!r}")
    normalized_mode = plain_mode.strip().lower()
    if normalized_mode in BLOCKED_GDS_MODES:
        raise ValueError(
            "GDS mutate/write modes are not allowed by Fractal derived-analysis policy"
        )
    if normalized_mode not in ALLOWED_GDS_MODES:
        raise ValueError(f"unsupported GDS mode: {plain_mode!r}")
    name = _label(algorithm, "algorithm", max_chars=128)
    if not _ALGORITHM_RE.match(name):
        raise ValueError(f"unsupported GDS algorithm name: {name!r}")
    # Allowlist, not denylist: only gds.* procedures may be planned.
    # A denylist of write words let apoc.periodic.iterate/commit,
    # apoc.refactor.cloneNodes and dbms.killQuery plan as read-side
    # GDS (Страж 2026-12-16); every non-gds namespace, and a bare
    # algorithm name with no procedure namespace, is refused. The
    # write-word check below still applies inside gds.*.
    if not name.startswith("gds.") or len(name) == len("gds."):
        raise ValueError(
            "GDS algorithm must be a gds.* read-side procedure")
    # Split camelCase too: pageRankWrite / graphDrop smuggled a blocked
    # word past the segment check as part of a longer segment.
    camel_split = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", ".", name)
    raw_segments = [part.lower() for part in re.split(r"[.\-_]", camel_split) if part]
    # A digit suffix does not launder a state-changing word:
    # pageRankWrite2 / gds.graph.drop2 / project2 planned as read-side.
    # Nor does spelling it one letter per segment ("w.r.i.t.e").
    segments = {part.rstrip("0123456789") for part in raw_segments}
    segments.add("".join(raw_segments).rstrip("0123456789"))
    # Skeleton twins do not launder a state-changing word either
    # (2026-12-17 probe): gds.graph.dr0p / pageRankWr1te / de1ete /
    # model.10ad / wrlte / deiete planned as read-side, because the
    # blocked check compared exact spellings while the rest of
    # Highlander folds l/I/1 and O/0 as one identity.  Fold both
    # sides the same way (S/5, B/8 stay distinct, as in the central
    # skeleton); stored algorithm name stays verbatim.
    _skeleton = str.maketrans({"0": "o", "1": "l", "i": "l"})
    segments |= {segment.translate(_skeleton) for segment in segments}
    blocked = _BLOCKED_ALGORITHM_SEGMENTS | {
        word.translate(_skeleton) for word in _BLOCKED_ALGORITHM_SEGMENTS
    }
    # All-lowercase concatenation has no camel boundary to split:
    # "pagerankwrite" / "graphdrop" / "projectcypher" carried the
    # blocked word as a segment affix, and "graphwritenode" buried a
    # long blocked word mid-segment.  Affix-check words of 4+ letters
    # ("set" stays exact-only, so subset/settings are not write
    # plans) and substring-check words of 5+ except "train"
    # (constraintScore is not a training plan; trainModel is already
    # caught as an exact camel segment).
    affix_words = {w for w in blocked if len(w) >= 4}
    buried_words = {
        w for w in blocked if len(w) >= 5 and w not in ("train", "traln")
    }
    concatenated = any(
        segment != word
        and not (
            (segment, word)
            in (("constraint", "train"), ("constralnt", "traln"))
        )
        and (segment.startswith(word) or segment.endswith(word))
        for segment in segments
        for word in affix_words
    ) or any(word in segment for segment in segments for word in buried_words)
    if segments & blocked or concatenated:
        raise ValueError(
            "GDS algorithm must be read-side; state-changing procedures are not allowed"
        )
    projection_name = _label(projection, "projection", max_chars=128, identifier=True)
    return {
        "kind": "GDS_ANALYSIS_PLAN",
        "algorithm": name,
        "mode": normalized_mode,
        "projection": projection_name,
        "ephemeral": projection_name.casefold() == "ephemeral",
        "results_authoritative": False,
        "writes_performed": False,
    }
