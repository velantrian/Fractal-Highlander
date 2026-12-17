"""Deterministic multi-glyph / caps twin detector (flag-only).

Standing judgement (Велан, pinned 2026-12-16): multi-glyph look-alikes
rn/m, cl/d, vv/w are NOT folded in pure-alpha prose or in any
identity/access/erasure key -- folding would merge honest distinct
words (burn/bum, clear/dear, cluster/duster) and names. The one
exception is the L1 dedupe skeleton for identifier-like tokens
(layers/l1_consolidation._fold_multi_glyph_skeleton). Likewise caps:
casefold merges case-distinct code names (Admin/admin, API/api,
True/true -- measured FP 8/8), so caps alone must not auto-merge
code either.

This module is the deterministic detector Gemini-curator asked for
(2026-12-16 23:05): it FLAGS candidate twin pairs for review / a
future NLI verifier, with explicit thresholds, and changes no merge,
refuse, identity or dedupe semantics anywhere. ``auto_merge`` is
structurally always False: AUTO_MERGE_THRESHOLD sits above any score
this detector can emit, so widening to pure-alpha folding or to
caps-code merging remains Велан's judgement call, never a heuristic
drift. Measured 2026-12-16 (hidden probe
multiglyph-caps-detector-probe-2026-12-16-2305.py): pure-alpha twin
FN 12/12 in L1 digest and identity key, caps-code FP 8/8 under
casefold, identifier-like twin TP 6/6 in L1, controls merged 0/14.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from core.access_gate import _identity_key

__all__ = [
    "TwinRisk", "assess_twin_risk", "flag_twin_candidates",
    "FLAG_THRESHOLD", "AUTO_MERGE_THRESHOLD",
]

# Explicit thresholds. A pair is flagged for review when either score
# reaches FLAG_THRESHOLD. No score reaches AUTO_MERGE_THRESHOLD:
# deterministic shape alone never authorises a merge (see docstring).
FLAG_THRESHOLD = 0.5
AUTO_MERGE_THRESHOLD = 1.1

_MAX_TOKEN_CHARS = 512
_MAX_CANDIDATES = 10_000
_MULTI_GLYPH_FOLD = (("rn", "m"), ("cl", "d"), ("vv", "w"))
_IDENTIFIER_LIKE_RE = re.compile(r"[0-9_-]")
_CONTEXTS = ("auto", "prose", "identifier", "code")
_KINDS = ("identical", "multi_glyph", "caps_only", "homoglyph",
          "respelling", "unrelated")
_LEVELS = ("identical", "likely_twin", "review", "caps_code_risk", "none")
# Blank-rendering glyphs other modules refuse in identifiers; here
# they only hide a twin from the detector, so comparison strips them.
# U+0640 tatweel and U+FFFD likewise only stretch/replace a glyph
# inside a token ("adـmin"/"admin", 2026-12-17 probe).
_BLANK_GLYPHS = frozenset(
    "ᅟᅠ⠀\u303f￼�ـ\U00013441\U00013442\U0001d159")
# Combining diacritical blocks need no range table: every member
# is Mn/Me (dropped in _normalised) or Cn (dropped earlier).


# Every (kind, level, twin_score, merge_fp_risk) row the detector
# emits, with the exact reasons it emits for that row; TwinRisk
# refuses any other combination -- including a forged reason such
# as "auto-merge authorised" riding on an honest row -- as forged
# (2026-12-17 probe).
_EMITTED = {
    ("identical", "identical", 1.0, 0.0): frozenset({
        "exact same spelling"}),
    ("unrelated", "none", 0.0, 0.0): frozenset({
        "empty token", "no visible token after normalisation",
        "no multi-glyph or caps relation"}),
    ("caps_only", "caps_code_risk", 0.25, 0.85): frozenset({
        "case-distinct code names must not auto-merge",
        "short acronym caps: API/api class risk"}),
    ("caps_only", "review", 0.5, 0.5): frozenset({
        "Capitalized/lower: name vs word ambiguous"}),
    ("caps_only", "likely_twin", 0.9, 0.1): frozenset({
        "caps/mixed-case respelling of one prose word"}),
    ("respelling", "likely_twin", 0.85, 0.35): frozenset({
        "identifier-like invisible/accent/padding twin"}),
    ("respelling", "review", 0.5, 0.5): frozenset({
        "invisible/accent/padding respelling -- NLI/Велан decides"}),
    ("homoglyph", "likely_twin", 0.85, 0.35): frozenset({
        "identifier-like homoglyph twin"}),
    ("homoglyph", "review", 0.5, 0.5): frozenset({
        "homoglyph pair: twin or honest distinct words -- "
        "NLI/Велан decides"}),
    ("multi_glyph", "likely_twin", 0.85, 0.35): frozenset({
        "identifier-like rn/m, cl/d or vv/w twin"}),
    ("multi_glyph", "review", 0.5, 0.5): frozenset({
        "pure-alpha multi-glyph pair: twin or honest distinct "
        "words (burn/bum) -- NLI/Велан decides"}),
}
_EMITTED_ROWS = frozenset(_EMITTED)


@dataclass(frozen=True)
class TwinRisk:
    """One pair assessment. ``flag`` = queue for review/NLI, never an
    accusation and never a merge; honest pairs (burn/bum) flag at the
    review level by design, which is exactly why auto_merge is off."""
    kind: str            # identical|multi_glyph|caps_only|homoglyph|
    #                      respelling|unrelated
    level: str           # identical|likely_twin|review|caps_code_risk|none
    twin_score: float    # P(same meaning, respelt), deterministic table
    merge_fp_risk: float  # P(honest distinct pair a merge would corrupt)
    flag: bool
    auto_merge: bool     # always False until Велан/NLI judgement
    reason: str

    def __post_init__(self):
        # Attestation honesty: direct construction or a forged pickle
        # state must not mint auto_merge=True or out-of-table scores
        # the detector itself can never emit (2026-12-17 probe).
        if type(self.kind) is not str or self.kind not in _KINDS:
            raise ValueError("twin_risk: unknown kind")
        if type(self.level) is not str or self.level not in _LEVELS:
            raise ValueError("twin_risk: unknown level")
        for name in ("twin_score", "merge_fp_risk"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0.0 <= value <= 1.0:
                raise ValueError(f"twin_risk: {name} outside [0, 1]")
        if type(self.flag) is not bool or type(self.auto_merge) is not bool:
            raise ValueError("twin_risk: flag/auto_merge must be bool")
        if self.auto_merge:
            raise ValueError(
                "twin_risk: auto_merge is never authorised by shape alone")
        if type(self.reason) is not str or len(self.reason) > 256:
            raise ValueError("twin_risk: reason must be a short plain str")
        expected_flag = (self.kind != "identical" and (
            self.twin_score >= FLAG_THRESHOLD
            or self.merge_fp_risk >= FLAG_THRESHOLD))
        if self.flag != expected_flag:
            raise ValueError("twin_risk: flag inconsistent with scores")
        # Only the (kind, level, scores) rows assess_twin_risk itself
        # emits are attestable; a forged row pairing e.g. kind
        # "unrelated" with level "identical" or twin_score 0.9 with
        # level "none" must not mint a detector verdict it never gave
        # (2026-12-17 probe).
        row = (self.kind, self.level, float(self.twin_score),
               float(self.merge_fp_risk))
        if row not in _EMITTED_ROWS:
            raise ValueError("twin_risk: kind/level/scores not emitted")
        if self.reason not in _EMITTED[row]:
            raise ValueError("twin_risk: reason not emitted for row")

    def __reduce__(self):
        return (TwinRisk, (self.kind, self.level, self.twin_score,
                           self.merge_fp_risk, self.flag,
                           self.auto_merge, self.reason))

    def __setstate__(self, state):
        if type(state) is not dict or set(state) != {
                "kind", "level", "twin_score", "merge_fp_risk",
                "flag", "auto_merge", "reason"}:
            raise ValueError("twin_risk: forged state")
        rebuilt = TwinRisk(**state)
        for name in state:
            object.__setattr__(self, name, getattr(rebuilt, name))


def _plain(value, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be str")
    if len(value) > _MAX_TOKEN_CHARS:
        raise ValueError(f"{field} exceeds {_MAX_TOKEN_CHARS} chars")
    return str.__getitem__(value, slice(None))


def _folded(token: str) -> str:
    return unicodedata.normalize("NFKC", token).casefold()


# ASCII is NFKC/NFD/NFC-stable and carries no combining marks, so a
# translate table does in C what the per-char category scan did in
# Python (~0.25 s per 300 heavy tokens, 2026-12-17 probe). Derived
# from the same category rules as _normalised; the ASCII Sm/Sc
# glyphs $+<=> survive the table so _drop_internal_symbols can
# apply the internal-only rule to them (|~^` drop everywhere, as in
# the non-ASCII path).
_ASCII_DROP = str.maketrans("", "", "".join(
    chr(cp) for cp in range(128)
    if chr(cp) not in "$+<=>"
    and (unicodedata.category(chr(cp)) in {
        "Cc", "Cf", "Cs", "Cn", "Co", "Zl", "Zp", "Zs",
        "Sm", "Sk", "Sc"}
        or unicodedata.category(chr(cp)).startswith("P"))))
_ASCII_INTERNAL_SYMBOL = re.compile(r"(?<=[A-Za-z0-9])[$+<=>]+(?=[A-Za-z0-9])")


def _drop_internal_symbols(text: str) -> str:
    """Drop Sm/Sk/Sc runs flanked by letters/numbers on both sides.

    A math/currency/modifier symbol between word chars is a
    separator ("ad+min"/"ad$min"/"ad←min" read unrelated while
    "ad-min" flagged, 2026-12-17 probe; Sm/Sk/Sc is the separator
    set memory_doctor/model_policy already use). At an edge it is
    part of the name ("C++"/"C" and "$100"/"100" stay distinct,
    pinned control), and other symbols (So: ©/°/★) or modifier
    letters/numbers (Lm/No: ʰ/²) carry visible meaning anywhere,
    so "ad©min"/"h₂o" do not collapse."""
    if text.isascii():
        return _ASCII_INTERNAL_SYMBOL.sub("", text)
    out = []
    i = 0
    while i < len(text):
        if unicodedata.category(text[i]) in {"Sm", "Sk", "Sc"}:
            j = i
            while j < len(text) and unicodedata.category(
                    text[j]) in {"Sm", "Sk", "Sc"}:
                j += 1
            flanked = (
                out and unicodedata.category(out[-1])[0] in "LN"
                and j < len(text)
                and unicodedata.category(text[j])[0] in "LN")
            if not flanked:
                out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _normalised(token: str) -> str:
    """Comparison-only form: padding, invisible/format/control and
    blank glyphs, and accent/stress marks must not hide a twin from
    a flag-only detector (\"bu\\u200brn\"/\"bum\", \"deléte\"/\"delete\",
    \"burn \"/\"bum\" all read unrelated, 2026-12-17 probe). Stored
    tokens stay verbatim; nothing merges on this form."""
    if token.isascii():
        return _drop_internal_symbols(
            token.translate(_ASCII_DROP)).casefold()
    text = unicodedata.normalize("NFKC", token).strip()
    # Internal space separators hide a twin too ("ad min"/"admin");
    # flag-only comparison drops them wherever they sit. Separator
    # punctuation likewise ("ad_min"/"ad-min"/"admin",
    # "well-known"/"wellknown" read unrelated, 2026-12-17 probe):
    # separator-differing spellings are exactly the review candidate,
    # never a merge. Unassigned (Cn) and private-use (Co) glyphs
    # render blank/unknown in most fonts and hid twins the same way.
    # Broken bar U+00A6 is So by category but a pipe twin by shape
    # (the identifier pipe/backslash registry refuses it likewise).
    # Sm/Sk/Sc symbols survive this pass; _drop_internal_symbols
    # below removes only the internal separator runs.
    text = "".join(
        ch for ch in text
        if ch not in _BLANK_GLYPHS and ch not in "|~^`\u00a6"
        and unicodedata.category(ch)
        not in {"Cc", "Cf", "Cs", "Cn", "Co", "Zl", "Zp", "Zs"}
        and not unicodedata.category(ch).startswith("P"))
    decomposed = unicodedata.normalize("NFD", text)
    # Nonspacing marks in every script, not only Latin diacritic
    # blocks: Hebrew niqqud, Arabic harakat, Thai tone marks and
    # Devanagari nukta hid twins the Latin ranges missed
    # (2026-12-17 probe). Enclosing marks (Me, e.g. U+0488) hid
    # twins too. Spacing marks (Mc) stay: they carry vowels. The
    # combining-diacritical blocks add nothing past Mn/Me here:
    # their only other members are Cn, already dropped above
    # (verified over all six blocks, 2026-12-17), so the per-char
    # range scan that dominated heavy-token cost is gone.
    text = "".join(
        ch for ch in decomposed
        if unicodedata.category(ch) not in {"Mn", "Me"})
    text = _drop_internal_symbols(
        unicodedata.normalize("NFC", text).strip())
    return text.casefold()


def _multi_fold(text: str) -> str:
    for twin, plain in _MULTI_GLYPH_FOLD:
        text = text.replace(twin, plain)
    return text


_MAX_FOLD_VARIANTS = 128


def _multi_variants(text: str) -> frozenset:
    """All multi-glyph fold parses, capped. Greedy replace reads
    "vvv" only as "wv"; the "vw" parse is the same twin respelt
    (2026-12-17 probe). The cap keeps a 512-char run of v's from
    exploding the variant set; past it the greedy fold still runs."""
    variants = {text}
    frontier = [text]
    while frontier and len(variants) <= _MAX_FOLD_VARIANTS:
        current = frontier.pop()
        for twin, plain in _MULTI_GLYPH_FOLD:
            start = 0
            while True:
                index = current.find(twin, start)
                if index < 0:
                    break
                folded = current[:index] + plain + current[index + 2:]
                if folded not in variants:
                    variants.add(folded)
                    frontier.append(folded)
                start = index + 1
    variants.add(_multi_fold(text))
    return frozenset(variants)


def _skeletons(norm: str) -> frozenset:
    # Both fold orders: identity-first turns "cl" into "c1" before
    # cl->d can fire, multi-first misses a homoglyph inside the
    # pair ("c" + palochka). A stacked twin matches on either order.
    skeletons = set()
    for variant in _multi_variants(norm):
        skeletons.add(_identity_key(variant))
    for variant in _multi_variants(_identity_key(norm)):
        skeletons.add(variant)
    return frozenset(skeletons)


def _skeleton_length_range(norm: str) -> tuple:
    """Conservative (min, max) length any skeleton of ``norm`` can
    have, without building the variant set. Each multi-glyph fold
    removes one char and at most half the chars can fold, so a
    variant keeps >= ceil(len/2); identity translation is 1:1 and
    casefold never shrinks a char below one, while its expansion is
    at most 3x. Disjoint ranges therefore prove no common skeleton
    -- the cheap refusal that keeps a short candidate scanned
    against heavy existing tokens ("v"*512) from paying the
    variant explosion per token (~1.3 s per 300, ~35 s at the
    10 000 cap, 2026-12-17 probe)."""
    n = len(norm)
    return ((n + 1) // 2, 3 * n)


class _Side:
    """One token's comparison forms, computed lazily once.

    flag_twin_candidates assesses one candidate against up to
    _MAX_CANDIDATES existing tokens; recomputing the candidate's
    normalised/skeleton forms per pair made a heavy candidate
    ("v"*200) cost ~0.31s per 300 existing (~10s at the cap,
    2026-12-17 probe). The candidate side is built once and reused;
    each existing side is still built exactly once."""

    __slots__ = ("raw", "_folded", "_norm", "_identity", "_skeletons")

    def __init__(self, raw: str):
        self.raw = raw
        self._folded = None
        self._norm = None
        self._identity = None
        self._skeletons = None

    @property
    def folded(self) -> str:
        if self._folded is None:
            self._folded = _folded(self.raw)
        return self._folded

    @property
    def norm(self) -> str:
        if self._norm is None:
            self._norm = _normalised(self.raw)
        return self._norm

    @property
    def identity(self) -> str:
        if self._identity is None:
            self._identity = _identity_key(self.norm)
        return self._identity

    @property
    def skeletons(self) -> frozenset:
        if self._skeletons is None:
            self._skeletons = _skeletons(self.norm)
        return self._skeletons


def _identifier_like(a: str, b: str, context: str) -> bool:
    return (context in ("identifier", "code")
            or bool(_IDENTIFIER_LIKE_RE.search(a)
                    or _IDENTIFIER_LIKE_RE.search(b)))


def _result(kind, level, twin, fp, reason) -> TwinRisk:
    return TwinRisk(
        kind=kind, level=level, twin_score=twin, merge_fp_risk=fp,
        flag=(kind != "identical"
              and (twin >= FLAG_THRESHOLD or fp >= FLAG_THRESHOLD)),
        auto_merge=twin >= AUTO_MERGE_THRESHOLD, reason=reason)


def assess_twin_risk(a: str, b: str, *, context: str = "auto") -> TwinRisk:
    """Assess one token pair. ``context`` is prose|identifier|code|auto;
    auto infers identifier-like from digit/_/- and acronym caps."""
    a = _plain(a, "a")
    b = _plain(b, "b")
    if type(context) is not str or context not in _CONTEXTS:
        raise ValueError(f"context must be one of {_CONTEXTS}")
    return _assess(_Side(a), _Side(b), context)


def _assess(sa: _Side, sb: _Side, context: str) -> TwinRisk:
    a, b = sa.raw, sb.raw
    if a == b:
        return _result("identical", "identical", 1.0, 0.0,
                       "exact same spelling")
    if not a or not b:
        return _result("unrelated", "none", 0.0, 0.0, "empty token")

    if sa.folded == sb.folded:
        # Caps-only difference. In code/identifier context case is
        # meaning (Admin class vs admin instance, API vs api), so the
        # merge-FP risk dominates; in prose a shout is the same word.
        if context in ("code", "identifier"):
            return _result("caps_only", "caps_code_risk", 0.25, 0.85,
                           "case-distinct code names must not auto-merge")
        if context == "auto":
            upper = [t for t in (a, b) if t.isupper()]
            if upper and min(len(a), len(b)) <= 3:
                return _result("caps_only", "caps_code_risk", 0.25, 0.85,
                               "short acronym caps: API/api class risk")
            if not upper:
                return _result("caps_only", "review", 0.5, 0.5,
                               "Capitalized/lower: name vs word ambiguous")
        return _result("caps_only", "likely_twin", 0.9, 0.1,
                       "caps/mixed-case respelling of one prose word")

    norm_a, norm_b = sa.norm, sb.norm
    if not norm_a or not norm_b:
        return _result("unrelated", "none", 0.0, 0.0,
                       "no visible token after normalisation")
    if norm_a == norm_b:
        # Same visible token once padding/invisible/accent respelling
        # is stripped: flag for review, never merge (café/cafe and
        # йога/иога are respellings a human/NLI must judge).
        if _identifier_like(a, b, context):
            return _result("respelling", "likely_twin", 0.85, 0.35,
                           "identifier-like invisible/accent/padding twin")
        return _result("respelling", "review", 0.5, 0.5,
                       "invisible/accent/padding respelling -- "
                       "NLI/Велан decides")

    if sa.identity == sb.identity:
        # Cross-script / same-script homoglyph twin (аdmin/admin,
        # ep1/epl, epO/ep0) under the central identity registry.
        if _identifier_like(a, b, context):
            return _result("homoglyph", "likely_twin", 0.85, 0.35,
                           "identifier-like homoglyph twin")
        return _result("homoglyph", "review", 0.5, 0.5,
                       "homoglyph pair: twin or honest distinct "
                       "words -- NLI/Велан decides")

    lo_a, hi_a = _skeleton_length_range(norm_a)
    lo_b, hi_b = _skeleton_length_range(norm_b)
    if lo_a <= hi_b and lo_b <= hi_a and sa.skeletons & sb.skeletons:
        # Multi-glyph rn/m, cl/d or vv/w respelling (caps may differ
        # too; skeleton is casefolded). Identifier-like twins are the
        # spoof shape L1 already folds; pure-alpha pairs include
        # honest distinct words, so they only reach review level.
        if _identifier_like(a, b, context):
            return _result("multi_glyph", "likely_twin", 0.85, 0.35,
                           "identifier-like rn/m, cl/d or vv/w twin")
        return _result("multi_glyph", "review", 0.5, 0.5,
                       "pure-alpha multi-glyph pair: twin or honest "
                       "distinct words (burn/bum) -- NLI/Велан decides")

    return _result("unrelated", "none", 0.0, 0.0,
                   "no multi-glyph or caps relation")


def flag_twin_candidates(candidate: str, existing, *,
                         context: str = "auto") -> list:
    """Flagged (existing_token, TwinRisk) pairs for one candidate,
    strongest twin_score first. Review queue only; merges nothing."""
    candidate = _plain(candidate, "candidate")
    # Context is refused up front: an empty existing must not let a
    # bogus context pass silently as "no twins" (2026-12-17 probe).
    if type(context) is not str or context not in _CONTEXTS:
        raise ValueError(f"context must be one of {_CONTEXTS}")
    if type(existing) in (str, bytes):
        raise TypeError("existing must be an iterable of tokens, not str")
    candidate_side = _Side(candidate)
    flagged = []
    seen = set()
    # Duplicate existing tokens are assessed once: a registry list
    # repeating one heavy token paid its skeleton cost per copy
    # (2026-12-17 probe). Bounded by the candidate cap below.
    assessed = {}
    # Lazy cap: materialising first let a generator run unbounded
    # before the bound refused it (2026-12-17 probe). Iteration is
    # caller code: a hostile __iter__/__next__/generator raising
    # KeyboardInterrupt/SystemExit/custom BaseException must fail
    # closed clean, never escape verbatim with its message; token
    # assessment stays outside so its own refusals stay exact.
    try:
        iterator = iter(existing)
    except BaseException:
        raise ValueError("existing iterable failed") from None
    index = 0
    while True:
        try:
            token = next(iterator)
        except StopIteration:
            break
        except BaseException:
            raise ValueError("existing iterable failed") from None
        if index >= _MAX_CANDIDATES:
            raise ValueError(
                f"existing exceeds {_MAX_CANDIDATES} tokens")
        index += 1
        token = _plain(token, "b")
        risk = assessed.get(token)
        if risk is None:
            risk = _assess(candidate_side, _Side(token), context)
            assessed[token] = risk
        if risk.flag and risk.kind != "identical" and token not in seen:
            seen.add(token)
            flagged.append((token, risk))
    flagged.sort(key=lambda pair: -pair[1].twin_score)
    return flagged
