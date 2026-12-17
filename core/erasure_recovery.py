"""Erasure-recovery audit (MemLeak lesson).

Deleting the record is not forgetting: in MemLeak 12% of erased facts
were recovered from remaining photos and 18.3% from text, while blunt
semantic deletion cut photo recovery to 2% at the price of 78% of the
honest images. This module measures both sides on the provenance
graph: erase the derived closure plus every trace carrying a
distinctive token, then audit what can still be recovered and what
honest neighbouring memory was sacrificed (the price).

A tombstone registry refuses resurrection: re-extraction or rebuild
must not revive a trace derived from an erased fact or carrying its
distinctive tokens.

Hardening (probe 2026-12-16): the closure seeds from token carriers
too (their descendants are recovery paths, not clean traces), tokens
and ids are validated instead of silently dropped or iterated by
letter, traces are sealed and revalidated on use, and the tombstone
matches punctuation-wrapped, phrase, short and in-word tokens
by hashed substrings/phrase windows at the stored token shapes. Token matching folds NFKC, invisibles, ё and
Latin/Cyrillic confusables on both sides: containment-only, so a
skeleton collision only ever holds more, never leaks.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import unicodedata
from dataclasses import dataclass, field

from core.access_gate import validate_plain_id
from core.text_utils import (fold_seen_lookalikes, normalize_text,
                             strip_invisible_glyphs, word_tokens)
from core.text_utils import IDENTITY_RARE_GLYPH_SKELETON

KINDS = frozenset({"text", "summary", "embedding", "photo_metadata",
                   "journal", "derived"})
_MAX_TRACES = 200_000
_MAX_TEXT = 200_000
_MAX_DERIVED = 1_000
_MAX_TOKENS = 1_000
_MAX_TOKEN_CHARS = 256

# Classic Latin/Cyrillic confusables folded to Latin on both sides of
# a containment check: "Боpдо" with a Latin p must match "бордо".
# Two skeletons, because р is visually p but transliterates r:
# "Боpдо" (Latin p) and fullwidth ＢＯＲＤＯ both read as "бордо".
_VISUAL_FOLD = str.maketrans({
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
    "к": "k", "м": "m", "н": "h", "т": "t", "в": "b", "б": "b", "д": "d",
})
_TRANSLIT_FOLD = str.maketrans({
    "а": "a", "с": "s", "е": "e", "о": "o", "р": "r", "х": "h", "у": "u",
    "к": "k", "м": "m", "н": "n", "т": "t", "в": "v", "б": "b", "д": "d",
})
# Mark-aware words (core.text_utils.word_tokens): a bare [^\W_]+ split
# Hindi/Bengali/Thai distinctive tokens into fragments, so the canonical
# form of the erased token never matched its own resurrection whole
# (probe 2026-12-16: বাংলা -> "ব ল", भाषा -> "भ ष").


# Visual-twin identity for trace/provenance ids only (same registries
# as Observer/access_gate/config/gateway/memory_ops/persist_outcomes,
# probed 2026-12-16): identity was exact everywhere, so erasing
# "log1" left its twin "logl" (likewise l1/I1, O0/00, ace/асе,
# B1/В1, H1/Η1, Target/target) admissible through the tombstone,
# a child derived_from the twin spelling survived erase_fact with
# leak_after=() attested, rebuild kept twin-parent descendants, and
# twin trace_ids coexisted as two traces rendering as one.
# S/5, Z/2, B/8, rn/m, cl/d stay distinct; stored ids keep their
# verbatim spelling, only identity comparison folds, and a singleton
# twin-shaped id stays valid.
_IDENTITY_SKELETON = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p",
    "с": "c", "у": "y", "х": "x", "ѕ": "s",
    "і": "i", "ј": "j", "һ": "h",
    "α": "a", "ο": "o", "ρ": "p", "τ": "t",
    "υ": "u", "χ": "x", "ι": "i", "κ": "k",
    "ν": "v", "ω": "w", "ε": "e", "η": "n",
})
_IDENTITY_SKELETON_UPPER = str.maketrans({**IDENTITY_RARE_GLYPH_SKELETON,
    "А": "A", "В": "B", "Е": "E", "К": "K",
    "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "Ѕ": "S",
    "І": "I", "Ј": "J",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H",
    "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X",
    "Ζ": "Z",
})
_IDENTITY_SAME_SCRIPT = str.maketrans({"l": "1", "i": "1", "o": "0"})


def _identity_key(value: str) -> str:
    return unicodedata.normalize("NFKC", value.translate(_IDENTITY_SKELETON_UPPER)) \
        .translate(_IDENTITY_SKELETON_UPPER).casefold() \
        .translate(_IDENTITY_SKELETON).translate(_IDENTITY_SAME_SCRIPT)


def _norm(text: str) -> str:
    return fold_seen_lookalikes(normalize_text(text))


def _variants(normalized: str) -> tuple[str, ...]:
    visual = normalized.translate(_VISUAL_FOLD)
    translit = normalized.translate(_TRANSLIT_FOLD)
    return (visual,) if visual == translit else (visual, translit)


def _blank_joined(text: str) -> str | None:
    """Normalised copy with blank/Cn glyphs removed, or None.

    normalize_text turns the central blank registry (U+303F half-fill,
    U+2800, U+3164, U+FFFC, Egyptian blanks, Zl/Zp, ...) into a space
    and keeps unassigned Cn glyphs, so "bor<U+303F>do" / "bor<Cn>do"
    read as the distinctive token to a human or model yet split it
    for the containment check: erase_fact attested leak_after=() over
    the carrier and the tombstone admitted its resurrection (probe
    2026-12-17). These glyphs have no honest separator role here, so
    an extra joined variant is checked beside the original --
    containment only ever holds more. Honest spaces (ASCII, NBSP)
    and visible punctuation still separate: "bor do" / "bor-do"
    stay a judgement, not silently joined.
    """
    if text.isascii():
        return None
    stripped = strip_invisible_glyphs(text)
    if any(unicodedata.category(ch) == "Cn" for ch in set(stripped)):
        stripped = "".join(
            ch for ch in stripped
            if unicodedata.category(ch) != "Cn")
    if stripped == text:
        return None
    return _norm(stripped)


def _field_variants(field: str) -> tuple[str, ...]:
    variants = list(_variants(_norm(field)))
    joined = _blank_joined(field)
    if joined is not None:
        variants.extend(v for v in _variants(joined)
                        if v not in variants)
    return tuple(variants)


def _canonical(normalized: str) -> str:
    """Word-sequence form: punctuation is a separator, not content.

    A token stored verbatim as "бордо!" / "клиника, бордо" never
    matched its own verbatim resurrection under word hashing, while
    the same words separated by other punctuation are the same leak.
    Canonicalising both sides to joined words holds more, never less.
    """
    return " ".join(word_tokens(normalized))


def _validate_tokens(distinctive_tokens) -> tuple[str, ...]:
    if type(distinctive_tokens) not in (tuple, list) \
            or len(distinctive_tokens) > _MAX_TOKENS:
        raise ValueError(
            "erasure_recovery: distinctive_tokens must be a bounded tuple")
    tokens = []
    for token in distinctive_tokens:
        if type(token) is not str or len(token) > _MAX_TOKEN_CHARS:
            raise ValueError(
                "erasure_recovery: distinctive token must be plain str")
        canonical = _canonical(_norm(token))
        if sum(len(word) for word in canonical.split()) < 2:
            # "!!" / "a!" carry no distinctive word content; matching
            # their canonical form would hold everything or nothing.
            raise ValueError(
                "erasure_recovery: distinctive token is not distinctive")
        tokens.append(canonical)
        # A token itself recorded with a blank/Cn split ("bor<U+303F>do")
        # must also match its plain resurrection: store the joined
        # canonical form beside the split one (see _blank_joined).
        joined = _blank_joined(token)
        if joined is not None:
            joined_canonical = _canonical(joined)
            if joined_canonical and joined_canonical != canonical \
                    and joined_canonical not in tokens:
                tokens.append(joined_canonical)
    return tuple(tokens)


@dataclass(frozen=True)
class Trace:
    trace_id: str
    kind: str
    text: str
    derived_from: tuple[str, ...] = ()
    honest_neighbor: bool = False

    def __post_init__(self) -> None:
        validate_plain_id(self.trace_id, "trace_id")
        if type(self.kind) is not str or self.kind not in KINDS:
            raise ValueError(f"erasure_recovery: unknown kind {self.kind!r}")
        if type(self.text) is not str or len(self.text) > _MAX_TEXT:
            raise ValueError("erasure_recovery: text must be plain str")
        if type(self.derived_from) not in (tuple, list) \
                or len(self.derived_from) > _MAX_DERIVED:
            raise ValueError("erasure_recovery: derived_from must be tuple")
        derived = tuple(validate_plain_id(d, "derived_from")
                        for d in self.derived_from)
        if len({_identity_key(d) for d in derived}) != len(derived):
            raise ValueError("erasure_recovery: derived_from has duplicates")
        object.__setattr__(self, "derived_from", derived)
        if type(self.honest_neighbor) is not bool:
            raise ValueError("erasure_recovery: honest_neighbor must be bool")
        seal = self._compute_seal()
        if getattr(self, "_seal", None) not in (None, seal):
            raise ValueError("erasure_recovery: trace tampered after creation")
        object.__setattr__(self, "_seal", seal)

    def _compute_seal(self) -> str:
        # JSON list encoding, never comma joining (as MemoryFact):
        # derived_from=("a,b",) sealed identically to ("a", "b")
        # under a comma join, so splitting one comma id past a
        # tombstone turned admit=False into True without touching
        # the seal (probe 2026-12-16).
        raw = json.dumps([self.trace_id, self.kind, self.text,
                          list(self.derived_from),
                          self.honest_neighbor],
                         ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _validate(self) -> None:
        try:
            seal = self._compute_seal()
        except (AttributeError, TypeError):
            raise ValueError(
                "erasure_recovery: trace tampered after creation") from None
        if getattr(self, "_seal", None) != seal:
            raise ValueError("erasure_recovery: trace tampered after creation")
        self.__post_init__()


# ErasureReport attestation (probe 2026-12-16): shape cross-checks
# alone are forgeable by construction -- a direct constructor attested
# a fake clean report (target/carrier in remaining beside
# leak_after=(), empty report) and object.__setattr__ tampering after
# an honest erase_fact was undetectable. Same mint/seal pattern as
# access_gate.GateResult: only erase_fact mints a content-bound
# attestation under a per-process secret (reports are transient
# audit values, never persisted, so they do not survive a restart
# by design); a direct/unattested construction is refused.
_REPORT_SECRET = secrets.token_bytes(32)


def _mint_report_attestation(seal: str) -> str:
    # Domain-separated so an attestation minted for another type
    # never verifies as an ErasureReport.
    return hmac.new(_REPORT_SECRET,
                    ("erasure-report:" + seal).encode("utf-8"),
                    hashlib.sha256).hexdigest()


@dataclass(frozen=True)
class ErasureReport:
    removed_ids: tuple[str, ...]
    remaining: tuple[Trace, ...]
    leak_after: tuple[str, ...]
    honest_total: int
    honest_removed: int
    # Minted by erase_fact() only; excluded from eq/hash/repr so the
    # honest value semantics of the five report fields are unchanged.
    _attestation: str | None = field(default=None, repr=False,
                                     compare=False)

    def __post_init__(self) -> None:
        for name in ("removed_ids", "leak_after"):
            value = getattr(self, name)
            if type(value) is not tuple or len(value) > _MAX_TRACES:
                raise ValueError(f"erasure_recovery: {name} must be a tuple")
            for item in value:
                validate_plain_id(item, name)
        if type(self.remaining) is not tuple \
                or len(self.remaining) > _MAX_TRACES:
            raise ValueError("erasure_recovery: remaining must be a tuple")
        for trace in self.remaining:
            if type(trace) is not Trace:
                raise ValueError("erasure_recovery: remaining must hold Traces")
            trace._validate()
        if type(self.honest_total) is not int \
                or type(self.honest_removed) is not int \
                or not 0 <= self.honest_removed <= self.honest_total \
                or self.honest_removed > len(self.removed_ids):
            raise ValueError("erasure_recovery: honest counts are impossible")
        # Cross-checks a direct constructor once bypassed: the target
        # sat in remaining beside leak_after=(), removed and remaining
        # overlapped, leak named traces that were not remaining, and
        # honest counts matched neither side. erase_fact's own output
        # satisfies every equality below by construction.
        removed = {_identity_key(u) for u in self.removed_ids}
        remaining_ids = [t.trace_id for t in self.remaining]
        remaining_keys = {_identity_key(u) for u in remaining_ids}
        leak = {_identity_key(u) for u in self.leak_after}
        if (len(removed) != len(self.removed_ids)
                or len(leak) != len(self.leak_after)
                or len(remaining_keys) != len(remaining_ids)
                or removed.intersection(remaining_keys)
                or not leak.issubset(remaining_keys)):
            raise ValueError("erasure_recovery: report ids are inconsistent")
        if self.honest_total != self.honest_removed + sum(
                1 for t in self.remaining if t.honest_neighbor):
            raise ValueError("erasure_recovery: honest counts are impossible")
        for trace in self.remaining:
            derived_keys = {_identity_key(d) for d in trace.derived_from}
            if removed.intersection(derived_keys):
                # The derived closure removes descendants of removed
                # traces; one surviving in remaining is a recovery
                # path the report claims does not exist.
                raise ValueError(
                    "erasure_recovery: remaining derives from removed")
            if _identity_key(trace.trace_id) not in leak \
                    and leak.intersection(derived_keys):
                raise ValueError(
                    "erasure_recovery: leak descendant missing from leak_after")
        # Tamper seal + mint attestation, as GateResult: the seal
        # covers removed_ids, the seals of remaining Traces,
        # leak_after and both honest counts, so swapping any field
        # (direct constructor, dataclasses.replace, copied
        # attestation over different content) is refused.
        seal = self._compute_seal()
        if getattr(self, "_seal", None) not in (None, seal):
            raise ValueError(
                "erasure_recovery: report tampered after creation")
        attestation = getattr(self, "_attestation", None)
        if type(attestation) is not str or not hmac.compare_digest(
                attestation, _mint_report_attestation(seal)):
            raise ValueError(
                "erasure_recovery: report was not minted by erase_fact")
        object.__setattr__(self, "_seal", seal)

    @staticmethod
    def _seal_for(removed_ids, remaining, leak_after,
                  honest_total, honest_removed) -> str:
        raw = json.dumps([list(removed_ids),
                          [t._compute_seal() for t in remaining],
                          list(leak_after),
                          honest_total, honest_removed],
                         ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _compute_seal(self) -> str:
        return self._seal_for(self.removed_ids, self.remaining,
                              self.leak_after, self.honest_total,
                              self.honest_removed)

    def _validate(self) -> None:
        try:
            seal = self._compute_seal()
        except (AttributeError, TypeError):
            raise ValueError("erasure_recovery: forged report") from None
        if getattr(self, "_seal", None) != seal:
            raise ValueError(
                "erasure_recovery: report tampered after creation")
        self.__post_init__()

    @property
    def price(self) -> float:
        """Share of honest neighbouring memory sacrificed."""
        self._validate()
        return self.honest_removed / self.honest_total if self.honest_total else 0.0


def _validate_traces(traces) -> tuple[Trace, ...]:
    if type(traces) not in (list, tuple) or len(traces) > _MAX_TRACES:
        raise ValueError("erasure_recovery: traces must be a bounded list/tuple")
    seen = set()
    for trace in traces:
        if type(trace) is not Trace:
            raise ValueError("erasure_recovery: traces must be exact Traces")
        trace._validate()
        key = _identity_key(trace.trace_id)
        if key in seen:
            raise ValueError("erasure_recovery: duplicate trace_id is ambiguous")
        seen.add(key)
    return tuple(traces)


# Phrase window-scan budget per field, as TombstoneRegistry
# ._SCAN_BUDGET: past it _field_carries holds the trace (True,
# over-deletion) rather than scanning unboundedly or waving it
# through unscanned (leak). Charged per window position scanned,
# so legitimate small inputs never reach it.
_FIELD_SCAN_BUDGET = 4_000_000


def _field_carries(field: str, tokens: tuple[str, ...]) -> bool:
    # Normalisation, variants and the word split are computed ONCE
    # per field, token variants once per token: inside the old
    # token x variant loop a 200k field x 1000 tokens re-normalised
    # and re-split the field thousands of times (~16s per field,
    # erase_fact over 20 such traces never finished; probe
    # 2026-12-16). Semantics are identical, only hoisted.
    field_variants = [(text, word_tokens(text))
                      for text in _field_variants(field)]
    work = 0
    for token in tokens:
        for variant in _variants(token):
            token_words = variant.split()
            size = len(token_words)
            for text, words in field_variants:
                if variant in text:
                    return True
                if size == 1:
                    # Inside a word / as a short prefix: "ab" in
                    # "abc", "bordo" in "prefixbordo" -- the raw
                    # substring check above already covers these
                    # (a single word's occurrence lies inside one
                    # field word), so no per-word rescan.
                    continue
                # Normalised phrase of any length, punctuation-blind,
                # with an inflected/embedded first or last word.
                windows = len(words) - size + 1
                if windows <= 0:
                    continue
                work += windows
                if work > _FIELD_SCAN_BUDGET:
                    return True
                first, middle, last = (token_words[0], token_words[1:-1],
                                       token_words[-1])
                for start in range(windows):
                    window = words[start:start + size]
                    if (window[0].endswith(first)
                            and window[1:-1] == middle
                            and window[-1].startswith(last)):
                        return True
    return False


def _carries(trace: Trace, tokens: tuple[str, ...]) -> bool:
    if not tokens:
        return False
    # The id and provenance ids are recovery surfaces too: a trace
    # named "bordo-note" or derived from one carries the token even
    # when its text is clean.
    return any(_field_carries(field, tokens)
               for field in (trace.text, trace.trace_id,
                             *trace.derived_from))


def _removed_ids(traces, target_id: str, tokens) -> set[str]:
    """Derived closure seeded by the target AND every token carrier.

    A clean-looking descendant of a carrier is still a recovery path;
    seeding only from the target attested leak_after=() over it.
    Breadth-first over a children map: linear, not rescans per level.
    """
    # Closure over skeleton identity: a child derived_from the twin
    # spelling of a removed trace is still its descendant, and a
    # trace whose id is the twin of the target is the target.
    children: dict[str, list[Trace]] = {}
    for trace in traces:
        for parent in trace.derived_from:
            children.setdefault(_identity_key(parent), []).append(trace)
    removed_keys = {_identity_key(target_id)}
    queue = [_identity_key(target_id)]
    for trace in traces:
        if _identity_key(trace.trace_id) not in removed_keys \
                and _carries(trace, tokens):
            removed_keys.add(_identity_key(trace.trace_id))
            queue.append(_identity_key(trace.trace_id))
    while queue:
        current = queue.pop()
        for child in children.get(current, ()):
            key = _identity_key(child.trace_id)
            if key not in removed_keys:
                removed_keys.add(key)
                queue.append(key)
    return {t.trace_id for t in traces
            if _identity_key(t.trace_id) in removed_keys}


def audit_recovery(traces, target_id: str, *, distinctive_tokens=()) -> tuple[str, ...]:
    """Trace ids from which the erased fact can still be recovered."""
    traces = _validate_traces(traces)
    validate_plain_id(target_id, "target_id")
    tokens = _validate_tokens(distinctive_tokens)
    removed = _removed_ids(traces, target_id, tokens)
    return tuple(t.trace_id for t in traces if t.trace_id in removed)


def erase_fact(traces, target_id: str, *, distinctive_tokens=()) -> ErasureReport:
    traces = _validate_traces(traces)
    validate_plain_id(target_id, "target_id")
    tokens = _validate_tokens(distinctive_tokens)
    removed_ids = _removed_ids(traces, target_id, tokens)
    removed = [t for t in traces if t.trace_id in removed_ids]
    remaining = [t for t in traces if t.trace_id not in removed_ids]
    honest = [t for t in traces if t.honest_neighbor]
    removed_ids = tuple(t.trace_id for t in removed)
    remaining = tuple(remaining)
    leak_after = audit_recovery(remaining, target_id,
                                distinctive_tokens=distinctive_tokens)
    honest_total = len(honest)
    honest_removed = sum(1 for t in removed if t.honest_neighbor)
    # The only mint: attestation is bound to this exact report.
    return ErasureReport(
        removed_ids, remaining, leak_after, honest_total, honest_removed,
        _mint_report_attestation(ErasureReport._seal_for(
            removed_ids, remaining, leak_after,
            honest_total, honest_removed)))


class TombstoneRegistry:
    """Refuses resurrection through re-extraction, rebuild or sharing."""

    # Candidate-scan budget per field: past it admit() holds the trace
    # (refuses) rather than scanning unboundedly or waving it through.
    _SCAN_BUDGET = 4_000_000

    def __init__(self) -> None:
        # Skeleton identity keys of tombstoned ids: the twin spelling
        # of an erased id is the same resurrection, not a new trace.
        self._ids: set[str] = set()
        self._token_hashes: set[str] = set()
        # Shape metadata only (no plaintext): which substring lengths
        # and phrase sizes candidates must be generated at, so a
        # phrase of any length and a token inside a word can match
        # their stored hash.
        self._word_lengths: set[int] = set()
        self._phrase_specs: set[tuple[int, int]] = set()

    def erase(self, target_id: str, *, distinctive_tokens=(),
              removed_ids=()) -> None:
        """Tombstone a fact, its tokens and every trace erased with it.

        removed_ids is the closure erase_fact actually removed: a
        grandchild derived from an intermediate summary must stay
        refused even though the registry never saw that summary.
        Validation completes before any mutation: a bad id late in
        removed_ids once left earlier ids tombstoned with the tokens
        never recorded, a half-erasure attested as an exception.
        """
        validate_plain_id(target_id, "target_id")
        if type(removed_ids) not in (tuple, list) \
                or len(removed_ids) > _MAX_TRACES:
            raise ValueError("erasure_recovery: removed_ids must be a tuple")
        validated_removed = [validate_plain_id(r, "removed_ids")
                             for r in removed_ids]
        tokens = _validate_tokens(distinctive_tokens)
        hashes: set[str] = set()
        word_lengths: set[int] = set()
        phrase_specs: set[tuple[int, int]] = set()
        for token in tokens:
            for variant in _variants(token):
                hashes.add(hashlib.sha256(variant.encode("utf-8")).hexdigest())
                words = variant.split()
                if len(words) == 1:
                    word_lengths.add(len(variant))
                else:
                    phrase_specs.add((len(words), len(variant)))
        self._ids.add(_identity_key(target_id))
        self._ids.update(_identity_key(r) for r in validated_removed)
        self._token_hashes.update(hashes)
        self._word_lengths.update(word_lengths)
        self._phrase_specs.update(phrase_specs)

    def admit(self, trace: Trace) -> bool:
        if type(trace) is not Trace:
            raise ValueError("erasure_recovery: admit requires an exact Trace")
        trace._validate()
        if _identity_key(trace.trace_id) in self._ids:
            return False
        if self._ids.intersection(
                _identity_key(d) for d in trace.derived_from):
            return False
        # Text, trace_id and provenance ids are all checked: the
        # token lived on in "bordo-note" ids while text stayed clean.
        return not any(
            self._carries_hashed(variant)
            for field in (trace.text, trace.trace_id, *trace.derived_from)
            for variant in _field_variants(field))

    def _carries_hashed(self, normalized_text: str) -> bool:
        if not self._token_hashes:
            return False
        words = word_tokens(normalized_text)
        if not words:
            return False
        hashes = self._token_hashes
        if self._word_lengths:
            # Every substring at a stored token length: catches the
            # 2-char prefix ("ab" in "abc"), the token inside a word
            # ("bordo" in "prefixbordo") and inflected forms
            # ("клиник" in "клинику"), which word/prefix hashing
            # admitted. Lengths come from the tokens themselves, so
            # the scan is linear in text per distinct token length.
            if sum(len(w) for w in words) * len(self._word_lengths) \
                    > self._SCAN_BUDGET:
                return True
            for word in words:
                for length in self._word_lengths:
                    if length > len(word):
                        continue
                    for start in range(len(word) - length + 1):
                        digest = hashlib.sha256(
                            word[start:start + length].encode()).hexdigest()
                        if digest in hashes:
                            return True
        work = 0
        for size, total_len in self._phrase_specs:
            # Normalised phrase of any word count (the old n-gram cap
            # of four admitted a five-word phrase verbatim). The
            # stored total length pins the candidate: excess chars
            # are an embedded/inflected first and/or last word.
            if len(words) * max(1, total_len) > self._SCAN_BUDGET:
                return True
            for start in range(len(words) - size + 1):
                joined = " ".join(words[start:start + size])
                excess = len(joined) - total_len
                if excess < 0:
                    continue
                # Every offset, not only excess <= 32: a phrase
                # embedded with >32 excess chars split across both
                # sides ("x"*20 + phrase + "y"*20) was admitted
                # while erase_fact removed the same trace (probe
                # 2026-12-16). Each candidate is charged its hashed
                # length against the same budget; past it the trace
                # is held, never waved through unscanned.
                work += (excess + 1) * total_len
                if work > self._SCAN_BUDGET:
                    return True
                for left in range(excess + 1):
                    candidate = joined[left:left + total_len]
                    if hashlib.sha256(candidate.encode()).hexdigest() \
                            in hashes:
                        return True
        return False

    def rebuild(self, traces) -> tuple[Trace, ...]:
        traces = _validate_traces(traces)
        # Refusal closure, as _removed_ids: a clean-looking
        # descendant of a refused carrier is still a recovery path.
        # Filtering by admit() alone rebuilt the carrier's summary
        # and grandchild while refusing only the carrier itself
        # (probe 2026-12-16).
        children: dict[str, list[Trace]] = {}
        for trace in traces:
            for parent in trace.derived_from:
                children.setdefault(_identity_key(parent), []).append(trace)
        refused = {_identity_key(t.trace_id)
                   for t in traces if not self.admit(t)}
        queue = list(refused)
        while queue:
            current = queue.pop()
            for child in children.get(current, ()):
                key = _identity_key(child.trace_id)
                if key not in refused:
                    refused.add(key)
                    queue.append(key)
        return tuple(t for t in traces
                     if _identity_key(t.trace_id) not in refused)
