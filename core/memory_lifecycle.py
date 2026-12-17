"""Bounded memory lifecycle policies inspired by external agent-memory systems.

This module is intentionally policy-only: scoring or consolidation planning never
writes to Graphiti/Neo4j. Persistence remains an explicit caller decision.
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import asdict, dataclass
from enum import Enum
from itertools import islice
from types import MappingProxyType
from typing import Iterable

from core.text_utils import (
    IDENTITY_RARE_GLYPH_SKELETON,
    MC_VIRAMA_GLYPHS,
    IDENTIFIER_COLON_LOOKALIKES, IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike, is_mixed_script_identifier,
)


class RecallMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    ALWAYS = "always"


class OriginClass(str, Enum):
    OWNER = "owner"
    AGENT_DERIVED = "agent_derived"
    UNTRUSTED = "untrusted"
    SYSTEM = "system"


TRIVIAL_CHAT = frozenset({
    "привет", "здравствуй", "здравствуйте", "спасибо", "ок", "окей",
    "hello", "hi", "thanks", "thank you", "yes", "no",
})
MEMORY_MARKERS = (
    "помни", "помнишь", "раньше", "до этого", "мы обсуждали", "мой проект",
    "предыдущ", "решение", "история", "remember", "previous", "before",
    "we discussed", "my project", "decision", "history",
)
# Above this size a turn cannot be trivial, so AUTO recall is decided without
# lower-casing/splitting/joining a copy of the whole message (the marker scan
# only ever changed the explanation, never the decision, for such turns).
_LONG_QUERY_CHARS = 4096
MAX_CONSOLIDATION_CANDIDATES = 5000

# Glyphs that render as blank space but are not whitespace, and the
# nine Mc viramas / musical stems that render as nothing on a foreign
# base: "..."/"$" attested a phantom candidate identity, "acc"+U+2800
# minted a twin beside "acc", and "при<virama>вет" missed the fast
# trivial-turn path a reader sees as «привет» (2026-12-16). Egyptian
# full/half blank (U+13441/U+13442, Lo) and the musical null notehead
# (U+1D159, So) are the same class — the local set lacked them, so a
# blank-only uuid attested PROMOTE_CANDIDATE and "велан"+blank minted
# a twin (probed 2026-12-16); lost signs U+13443-U+13446 and real
# noteheads/hieroglyphs stay visible.
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
# Egyptian mirror/damaged modifiers and the Khitan filler (Mn) render
# as nothing and join the word a reader sees, like Cf glue in the
# centre: "при<khitan>вет" missed the trivial-turn path.
_FORMAT_MODIFIERS = frozenset(
    "\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
# Of the blank glyphs, these read as a gap between words; U+034F and
# U+17B4/U+17B5 join instead and are dropped in classification.
_BLANK_SEPARATORS = frozenset(
    "\u115f\u1160\u2800\u303f\u3164\uffa0\ufffc"
    "\U00013441\U00013442\U0001d159")
_BLANK_JOINERS = _BLANK_GLYPHS - _BLANK_SEPARATORS


def _has_visible_base(value: str) -> bool:
    """A letter, number or pictograph a reader can inspect.

    Punctuation/currency/math symbols alone ("...", "$", "+"), a lone
    visible Mc vowel sign, blank glyphs and private-use/unassigned
    codepoints are not an identity base; "$100", "☀", "का" and
    "Велан" are.
    """
    return any(
        ch not in _BLANK_GLYPHS and ch not in _MC_VIRAMAS
        and unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                         "Nd", "Nl", "No", "So")
        for ch in value
    )


def _is_invisible_echo(ch: str) -> bool:
    return (
        ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS
        or unicodedata.category(ch)
        in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Mn", "Me"}
    )


_MAX_ENUM_CHARS = 64


def _plain_str(value) -> str | None:
    """Stored text as an exact plain str, ignoring subclass overrides.

    A str subclass whose strip()/lower()/__len__ lie could attest
    "owner"/"off" over a stored "untrusted"/"always"; rebuilding from
    the stored content via unbound base-class access closes that.
    """
    if not isinstance(value, str):
        return None
    return str.__getitem__(value, slice(None))


def _coerce_enum(enum_cls, value, label: str):
    if type(value) is enum_cls:
        return value
    if isinstance(value, str) and str.__len__(value) <= _MAX_ENUM_CHARS:
        try:
            return enum_cls(_plain_str(value).strip().lower())
        except ValueError:
            pass
    # Never echo the rejected value: a 100k-char or newline-bearing
    # "origin_class" must not be copied verbatim into plans and logs.
    raise ValueError(f"invalid {label}")


def should_recall(query: str, mode: str | RecallMode = RecallMode.AUTO) -> tuple[bool, str]:
    """Return a conservative pre-reply retrieval decision with an explanation.

    AUTO skips only obviously trivial turns. Substantive or ambiguous queries
    still retrieve memory, preserving recall quality over token savings.
    """
    selected = _coerce_enum(RecallMode, mode, "recall mode")
    if not isinstance(query, str):
        raise TypeError("query must be a string")
    if selected is RecallMode.OFF:
        return False, "recall mode is off"
    if selected is RecallMode.ALWAYS:
        return True, "recall mode is always"
    if str.__len__(query) > _LONG_QUERY_CHARS:
        # Stored-content scan: a subclass __len__/strip() must not hide
        # a huge substantive query behind a trivial attestation, and
        # no lower-cased copy of the whole message is built.
        if not any(not ch.isspace() and ch not in _BLANK_GLYPHS
                   and ch not in _FORMAT_MODIFIERS
                   for ch in str.__iter__(query)):
            return False, "empty query"
        return True, "conservative auto recall for substantive query"
    plain = _plain_str(query)
    # Classification only, original text unaltered: blank glyphs read
    # as a gap (word separator), Cf/Mc-virama glyphs render as nothing
    # and join the word the reader sees.
    if any(ch in _BLANK_GLYPHS or ch in _MC_VIRAMAS
           or ch in _FORMAT_MODIFIERS
           or unicodedata.category(ch) == "Cf" for ch in plain):
        plain = "".join(
            " " if ch in _BLANK_SEPARATORS else ch
            for ch in plain
            if ch not in _MC_VIRAMAS
            and ch not in _BLANK_JOINERS
            and ch not in _FORMAT_MODIFIERS
            and unicodedata.category(ch) != "Cf"
        )
    text = " ".join(plain.strip().lower().split())
    if not text:
        return False, "empty query"
    if text in TRIVIAL_CHAT:
        return False, "trivial conversational turn"
    if any(marker in text for marker in MEMORY_MARKERS):
        return True, "explicit memory/history signal"
    if len(text) <= 12 and text.rstrip("!?.,") in TRIVIAL_CHAT:
        return False, "short trivial conversational turn"
    return True, "conservative auto recall for substantive query"


@dataclass(frozen=True)
class PromotionSignals:
    relevance: float = 0.0
    frequency: float = 0.0
    query_diversity: float = 0.0
    recency: float = 0.0
    consolidation: float = 0.0
    conceptual_richness: float = 0.0

    def normalized(self) -> "PromotionSignals":
        if type(self) is not PromotionSignals:
            raise TypeError("signals must be PromotionSignals")
        values = {}
        stored = object.__getattribute__(self, "__dict__")
        for key in PROMOTION_WEIGHTS:
            value = dict.get(stored, key, 0.0)
            # bool/str/None are not measurements, and a non-finite signal must
            # not silently become 0.0 (NaN) or a perfect 1.0 (inf). Exact
            # base-class conversion: a float/int subclass __float__/__int__
            # must not attest 1.0 over a stored 0.0.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"signal {key} must be a finite number")
            try:
                number = float.__float__(value) if isinstance(value, float) \
                    else float(int.__int__(value))
            except OverflowError:
                # A huge int (10**400) is not a measurement; OverflowError
                # must not sink explain_promotion or a whole plan.
                raise ValueError(f"signal {key} must be a finite number") from None
            if not math.isfinite(number):
                raise ValueError(f"signal {key} must be a finite number")
            values[key] = min(1.0, max(0.0, number))
        return PromotionSignals(**values)


# Matches the six documented OpenClaw signal weights so the source pattern stays
# traceable. Fractal keeps its own data model and does not copy OpenClaw storage.
# Read-only: a caller mutating a returned explanation must not rewrite policy
# for every later decision in the process.
PROMOTION_WEIGHTS = MappingProxyType({
    "relevance": 0.30,
    "frequency": 0.24,
    "query_diversity": 0.15,
    "recency": 0.15,
    "consolidation": 0.10,
    "conceptual_richness": 0.06,
})
PROMOTION_THRESHOLD = 0.75
MIN_RECALL_COUNT = 3
MIN_UNIQUE_QUERIES = 3


_MAX_COUNT = 10 ** 12


def _validate_count(value, label: str) -> int:
    # The cap keeps explanations JSON-serialisable: an unbounded int
    # (10**5000) was echoed verbatim and crashed json.dumps on the
    # int-to-string digit limit.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be a non-negative integer")
    # Exact stored value: an int subclass with lying __lt__/__gt__
    # attested recall_count=0 as passing the >=3 gate.
    plain = int.__int__(value)
    if plain < 0 or plain > _MAX_COUNT:
        raise ValueError(f"{label} must be a non-negative integer")
    return plain


def explain_promotion(
    signals: PromotionSignals,
    *,
    origin_class: str | OriginClass = OriginClass.OWNER,
    recall_count: int = 0,
    unique_queries: int = 0,
) -> dict:
    """Return an auditable, side-effect-free promotion decision.

    `untrusted` and `system` are structurally ineligible. Frequency can never
    promote them into durable memory. Eligible candidates must pass score,
    recall-count, and query-diversity gates together.
    """
    if type(signals) is not PromotionSignals:
        # Exact type only: a subclass overriding normalized() could
        # attest perfect signals the stored fields never had.
        raise TypeError("signals must be PromotionSignals")
    origin = _coerce_enum(OriginClass, origin_class, "origin_class")
    recall_count = _validate_count(recall_count, "recall_count")
    unique_queries = _validate_count(unique_queries, "unique_queries")
    normalized = signals.normalized()
    values = asdict(normalized)
    contributions = {
        key: round(values[key] * weight, 6)
        for key, weight in PROMOTION_WEIGHTS.items()
    }
    score = round(sum(contributions.values()), 6)

    blockers: list[str] = []
    if origin in {OriginClass.UNTRUSTED, OriginClass.SYSTEM}:
        blockers.append(f"origin_class={origin.value} is structurally ineligible")
    if recall_count < MIN_RECALL_COUNT:
        blockers.append(f"recall_count<{MIN_RECALL_COUNT}")
    if unique_queries < MIN_UNIQUE_QUERIES:
        blockers.append(f"unique_queries<{MIN_UNIQUE_QUERIES}")
    if score < PROMOTION_THRESHOLD:
        blockers.append(f"score<{PROMOTION_THRESHOLD}")

    decision = "PROMOTE_CANDIDATE" if not blockers else "KEEP_EPISODIC"
    return {
        "decision": decision,
        "score": score,
        "origin_class": origin.value,
        "recall_count": recall_count,
        "unique_queries": unique_queries,
        "thresholds": {
            "promote": PROMOTION_THRESHOLD,
            "min_recall_count": MIN_RECALL_COUNT,
            "min_unique_queries": MIN_UNIQUE_QUERIES,
        },
        "signals": values,
        "weights": dict(PROMOTION_WEIGHTS),
        "contributions": contributions,
        "blockers": blockers,
        "writes_performed": False,
    }


_MAX_UUID_CHARS = 200


def _clean_candidate_uuid(value) -> str | None:
    """Canonical candidate identity, or None when it cannot be trusted.

    A padded, zero-width, bidi or Cyrillic/Latin homoglyph variant of an
    existing uuid is a look-alike identity, not a second candidate: exact
    string dedupe let every variant promote separately. Pure Cyrillic or
    pure Latin ids stay valid; only the mix and format chars are refused.
    """
    if not isinstance(value, str) or str.__len__(value) > _MAX_UUID_CHARS:
        return None
    # Exact stored identity: padding is refused, not canonicalised
    # into another candidate, and subclass strip() cannot rename it.
    cleaned = _plain_str(value)
    if not cleaned or cleaned != cleaned.strip():
        return None
    if any(ch.isspace() for ch in cleaned):
        return None
    if any(ch in "/\\[]{}()<>"
           or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
           # Box/colon separator twins (central registries): render as
           # "velan|x"/"velan:x" yet keyed a parallel id beside it.
           or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
           or ch in IDENTIFIER_COLON_LOOKALIKES
           # Dash/underscore/apostrophe twins ("acc\u20101") rendered
           # as "acc-1" yet promoted as a second candidate beside it
           # (2026-12-16 probe); honest ASCII -/_/. stay legal.
           or ch in IDENTIFIER_SEPARATOR_LOOKALIKES
           # Pipe/backslash twins ("acc\u00a6x", "acc\u2216x") rendered
           # as the honest "acc|x" yet promoted beside it -- this
           # guard never imported the central registry identity/
           # authorship already use (probed 2026-12-16); honest
           # ASCII "|" stays legal, honest "\\" stays refused above.
           or ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES
           for ch in cleaned):
        return None
    if has_identifier_dot_lookalike(cleaned):
        return None
    if any(ch in _BLANK_GLYPHS or unicodedata.category(ch)
           in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp", "Mn", "Me"}
           for ch in cleaned):
        return None
    if not _has_visible_base(cleaned):
        return None
    if is_mixed_script_identifier(cleaned):
        return None
    # Greek/fullwidth/combining look-alikes of a Latin id are the same
    # parallel-identity trick in another script: any non-ASCII letter
    # mixed with ASCII letters, or a form NFKC would rewrite (fullwidth,
    # ligatures, combining marks), is not a canonical identifier. Pure
    # Cyrillic/Greek ids stay valid.
    letters = [ch for ch in cleaned if ch.isalpha()]
    if any(ch.isascii() for ch in letters) \
            and any(not ch.isascii() for ch in letters):
        return None
    if unicodedata.normalize("NFKC", cleaned) != cleaned:
        return None
    return cleaned


# Cyrillic/Greek letters that render as Latin ones. Mixed-script ids are
# already refused above, but a *pure* Cyrillic "асс" (а+с+с) still renders
# as Latin "acc": exact-string dedupe promoted both, counting one
# candidate twice as new evidence. The skeleton is used only to spot a
# twin inside one plan; a pure Cyrillic/Greek id alone stays valid.
_CONFUSABLE_SKELETON = str.maketrans({
    # Cyrillic look-alikes (after casefold)
    "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h",
    "о": "o", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x",
    "і": "i", "ј": "j", "ѕ": "s", "һ": "h", "ԁ": "d", "ё": "e",
    # Greek look-alikes
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k",
    "μ": "u", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u",
    "χ": "x", "ω": "w",
})
# Upper twins folded BEFORE casefold (same registry as
# Observer/access_gate/config/provenance/settlement): casefold alone
# turned Greek Η/Μ/Ν into η/μ/ν, which the lower skeleton reads as
# n/u/v, so "H1" beside "Η1", "M1"/"Μ1", "N1"/"Ν1" and "Z1"/"Ζ1"
# promoted as two candidates (2026-12-16 probe).
_CONFUSABLE_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
# Same-script visual twins: l/I/1 and O/0 render as one glyph in most
# fonts, so "l1" beside "I1" and "O0" beside "00" are one candidate
# named twice, not two. S/5, Z/2, B/8 and multi-glyph rn/m, cl/d stay
# distinct (judgement, as in Observer/access_gate).
_SAME_SCRIPT_SKELETON = str.maketrans({"l": "1", "i": "1", "o": "0"})
# Pipe/backslash twins fold in the skeleton too (same fold as
# identity/config): a twin that reached a candidate identity before
# the entrance refusal still collides with the honest spelling here,
# so "acc|x" beside "acc\u00a6x" is one candidate, never two
# promotions. The whole registry folds onto "|": an honest backslash
# is refused in _clean_candidate_uuid, so "|" is the only honest
# glyph of the class and no honest/honest collision is possible.
_PIPE_BACKSLASH_SKELETON = str.maketrans(
    {ord(ch): "|" for ch in IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES})


def _identity_key(uuid: str) -> str:
    """Dedupe key: NFKC+casefold identity (as in derived_graph/migrations)
    plus the confusable skeleton, so case/script twins are one candidate."""
    folded = unicodedata.normalize("NFKC", uuid.translate(_CONFUSABLE_SKELETON_UPPER)) \
        .translate(_CONFUSABLE_SKELETON_UPPER).casefold()
    return folded.translate(_CONFUSABLE_SKELETON) \
        .translate(_SAME_SCRIPT_SKELETON) \
        .translate(_PIPE_BACKSLASH_SKELETON)


def _invalid_candidate(uuid, reason: str) -> dict:
    return {
        "uuid": uuid,
        "explanation": {
            "decision": "KEEP_EPISODIC",
            "score": None,
            "blockers": [f"invalid candidate: {reason}"],
            "writes_performed": False,
        },
    }


# An honest candidate carries a handful of fields; a 200k-key dict made
# every _field lookup scan unbounded attacker-controlled pairs before
# any cap applied (2026-12-16 probe). Past the cap the candidate is
# invalid (fail-closed), never partially read.
MAX_CANDIDATE_FIELDS = 128


def _field(item: dict, key: str, default=None):
    # Stored pairs only, exact plain-str keys: dict.get honours a
    # stored EqStr key with forged hash/eq, so a candidate with no
    # real origin_class attested "owner" and promoted (2026-12-16
    # probe). Same pattern as dedupe_review._field.
    for stored_key, value in islice(dict.items(item),
                                    MAX_CANDIDATE_FIELDS + 1):
        if type(stored_key) is str and stored_key == key:
            return value
    return default

def plan_consolidation(candidates: Iterable[dict]) -> dict:
    """Build a three-stage consolidation plan without mutating memory.

    collect: preserve source identity/origin
    patterns: group recurring themes at a higher layer
    promotion: evaluate candidates through explicit deterministic gates

    One malformed candidate never sinks the whole plan and never promotes:
    it is kept episodic with the reason named. A candidate without a usable
    uuid has no identity to promote, and a repeated uuid promotes at most
    once per plan (a repeat is not new evidence).
    """
    if isinstance(candidates, (str, bytes, dict)) or candidates is None:
        raise TypeError("candidates must be an iterable of candidate dicts")
    # A list/tuple/set subclass __iter__ invented a PROMOTE
    # candidate over empty storage (2026-12-16 probe); read the
    # stored container via the base class. Plain generators stay
    # trusted, bounded by the cap below.
    stored = candidates
    for base in (list, tuple, set, frozenset):
        if isinstance(candidates, base):
            stored = base.__iter__(candidates)
            break
    try:
        items = list(islice(stored,
                            MAX_CONSOLIDATION_CANDIDATES + 1))
    except Exception:
        raise ValueError("candidates iterable failed") from None
    if len(items) > MAX_CONSOLIDATION_CANDIDATES:
        raise ValueError(
            f"too many candidates: plan at most {MAX_CONSOLIDATION_CANDIDATES} per call"
        )
    evaluated = []
    seen_uuids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            evaluated.append(_invalid_candidate(None, "candidate is not an object"))
            continue
        if dict.__len__(item) > MAX_CANDIDATE_FIELDS:
            evaluated.append(_invalid_candidate(
                None, f"too many candidate fields: {dict.__len__(item)}"))
            continue
        # Stored pairs only: a dict subclass get() attested
        # origin_class="owner", counts 9 and perfect signals over a
        # stored untrusted candidate with no evidence.
        raw_uuid = _field(item, "uuid")
        uuid = _clean_candidate_uuid(raw_uuid)
        if uuid is None:
            # Echo only a short inert string: a 100k-char or
            # newline-bearing "uuid" must not be copied verbatim into
            # every plan (and log) that rejects it.
            plain_uuid = _plain_str(raw_uuid) if isinstance(raw_uuid, str) \
                and str.__len__(raw_uuid) <= _MAX_UUID_CHARS else None
            echo = plain_uuid if plain_uuid is not None \
                and not any(_is_invisible_echo(ch)
                            for ch in plain_uuid) else None
            reason = "missing uuid" if not (plain_uuid and plain_uuid.strip()) \
                else "uuid is not a canonical identifier"
            evaluated.append(_invalid_candidate(echo, reason))
            continue
        # Twin identity, not exact string: "ACC"/"acc" and pure-Cyrillic
        # "асс" of Latin "acc" are one candidate, not new evidence.
        identity = _identity_key(uuid)
        if identity in seen_uuids:
            evaluated.append(_invalid_candidate(uuid, "duplicate uuid in plan"))
            continue
        seen_uuids.add(identity)
        raw = _field(item, "signals", {})
        if not isinstance(raw, dict):
            evaluated.append(_invalid_candidate(uuid, "signals is not an object"))
            continue
        if dict.__len__(raw) > 64:
            evaluated.append(_invalid_candidate(
                uuid, f"too many signal fields: {dict.__len__(raw)}"))
            continue
        unknown = [key for key in dict.keys(raw)
                   if not (type(key) is str and key in PROMOTION_WEIGHTS)]
        if unknown:
            # Bounded inert echo: joining every unknown name verbatim
            # copied megabytes of attacker text into the plan.
            shown = ", ".join(
                "".join(ch if ch.isprintable()
                        and not _is_invisible_echo(ch) else "?"
                        for ch in _plain_str(key)[:40])
                if isinstance(key, str) else "<non-string>"
                for key in unknown[:5])
            suffix = f" (+{len(unknown) - 5} more)" if len(unknown) > 5 else ""
            evaluated.append(_invalid_candidate(
                uuid, f"unknown signal fields: {shown}{suffix}"))
            continue
        try:
            explanation = explain_promotion(
                PromotionSignals(**{
                    field: _field(raw, field, 0.0)
                    for field in PROMOTION_WEIGHTS
                }),
                origin_class=_field(item, "origin_class",
                                      OriginClass.UNTRUSTED.value),
                recall_count=_field(item, "recall_count", 0),
                unique_queries=_field(item, "unique_queries", 0),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            evaluated.append(_invalid_candidate(uuid, str(exc)))
            continue
        evaluated.append({"uuid": uuid, "explanation": explanation})
    return {
        "mode": "DRY_RUN",
        "stages": ["collect", "patterns", "promotion"],
        "candidate_count": len(items),
        "candidates": evaluated,
        "writes_performed": False,
    }
