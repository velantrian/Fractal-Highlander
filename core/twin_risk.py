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
_BLANK_GLYPHS = frozenset(
    "ᅟᅠ⠀\u303f￼\U00013441\U00013442\U0001d159")
# Combining diacritical blocks: stress/accent marks (incl. the
# precomposed forms NFKC creates, decomposed again in _normalised).
_DIACRITIC_RANGES = ((0x0300, 0x036F), (0x1AB0, 0x1AFF),
                     (0x1DC0, 0x1DFF), (0x20D0, 0x20FF),
                     (0xFE00, 0xFE0F), (0xFE20, 0xFE2F))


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


def _normalised(token: str) -> str:
    """Comparison-only form: padding, invisible/format/control and
    blank glyphs, and accent/stress marks must not hide a twin from
    a flag-only detector (\"bu\\u200brn\"/\"bum\", \"deléte\"/\"delete\",
    \"burn \"/\"bum\" all read unrelated, 2026-12-17 probe). Stored
    tokens stay verbatim; nothing merges on this form."""
    text = unicodedata.normalize("NFKC", token).strip()
    text = "".join(
        ch for ch in text
        if ch not in _BLANK_GLYPHS
        and unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Zl", "Zp"})
    decomposed = unicodedata.normalize("NFD", text)
    text = "".join(
        ch for ch in decomposed
        if not any(lo <= ord(ch) <= hi for lo, hi in _DIACRITIC_RANGES))
    return unicodedata.normalize("NFC", text).strip().casefold()


def _multi_fold(text: str) -> str:
    for twin, plain in _MULTI_GLYPH_FOLD:
        text = text.replace(twin, plain)
    return text


def _skeletons(token: str) -> frozenset:
    # Both fold orders: identity-first turns "cl" into "c1" before
    # cl->d can fire, multi-first misses a homoglyph inside the
    # pair ("c" + palochka). A stacked twin matches on either order.
    norm = _normalised(token)
    return frozenset({
        _identity_key(_multi_fold(norm)),
        _multi_fold(_identity_key(norm)),
    })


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
    if a == b:
        return _result("identical", "identical", 1.0, 0.0,
                       "exact same spelling")
    if not a or not b:
        return _result("unrelated", "none", 0.0, 0.0, "empty token")

    if _folded(a) == _folded(b):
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

    norm_a, norm_b = _normalised(a), _normalised(b)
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

    if _identity_key(norm_a) == _identity_key(norm_b):
        # Cross-script / same-script homoglyph twin (аdmin/admin,
        # ep1/epl, epO/ep0) under the central identity registry.
        if _identifier_like(a, b, context):
            return _result("homoglyph", "likely_twin", 0.85, 0.35,
                           "identifier-like homoglyph twin")
        return _result("homoglyph", "review", 0.5, 0.5,
                       "homoglyph pair: twin or honest distinct "
                       "words -- NLI/Велан decides")

    if _skeletons(a) & _skeletons(b):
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
    if type(existing) in (str, bytes):
        raise TypeError("existing must be an iterable of tokens, not str")
    flagged = []
    seen = set()
    # Lazy cap: materialising first let a generator run unbounded
    # before the bound refused it (2026-12-17 probe).
    for index, token in enumerate(existing):
        if index >= _MAX_CANDIDATES:
            raise ValueError(
                f"existing exceeds {_MAX_CANDIDATES} tokens")
        risk = assess_twin_risk(candidate, token, context=context)
        if risk.flag and risk.kind != "identical" and token not in seen:
            seen.add(token)
            flagged.append((token, risk))
    flagged.sort(key=lambda pair: -pair[1].twin_score)
    return flagged
