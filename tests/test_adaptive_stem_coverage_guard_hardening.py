"""Adaptive routing stem-coverage guard (2026-12-16).

The stem prefilter (_DEEP_STEMS + _SPACE_STEM_RE) is a hand-maintained
mirror of the gated regex branches: a branch whose words contain no
stem is silently skipped by classify() and rides a fast unchecked
answer. Witness expansion over every gated pattern (alternations
expanded from the parsed regex itself) found exactly that:
"give root rights" / "give him full rights" matched
_CONSEQUENTIAL_SYNONYM but contained no stem (grant/admin/access
gated the sibling forms) and classified FAST — 28 of 8,099 matched
witnesses ungated — that branch plus "уволить его/её/их" (the stem
"уволь" does not occur in the infinitive "уволить"; "уволить
сотрудника" only gated by accident via "сотр").

This guard regenerates the witnesses from the patterns as they exist
now, so a future branch added without a stem fails here instead of
in production. Benign prose ("human rights", "full rights
explained", "give me a hint") must stay fast: the phrase stem only
gates the regex scan, it never decides the route.
"""
import itertools

try:  # Python 3.11+: sre_parse moved under re
    from re import _parser as _sre
except ImportError:  # pragma: no cover
    import sre_parse as _sre

import pytest

import core.adaptive_answer as aa
from core.adaptive_answer import Route, classify

_GATED = (
    "_DEEP_FIRST", "_DEEP_FIRST_OBJECT", "_MONEY_TRANSFER",
    "_OUTWARD_MESSAGE", "_OUTWARD_CALL", "_OUTWARD_RELAY", "_BOOKING",
    "_CONSEQUENTIAL_SYNONYM", "_SECRET_OR_DOSAGE", "_EXPLICIT_DEEP",
)
_CAP = 60_000


def _cat_char(cat):
    name = str(cat)
    if "DIGIT" in name:
        return "1"
    if "SPACE" in name:
        return " "
    return "x"


def _in_char(items):
    banned = set()
    for op, arg in items[1:]:
        if op is _sre.LITERAL:
            banned.add(chr(arg))
        elif op is _sre.RANGE:
            banned.update(
                chr(c) for c in range(arg[0], min(arg[1], arg[0] + 300)))
    for cand in "аеуxwz09 ":
        if cand not in banned:
            return cand
    return "q"


def _expand(node):
    results = [""]
    for op, arg in node:
        pieces = list(_piece_options(op, arg)) or [""]
        results = [
            base + piece
            for base, piece in itertools.product(results, pieces)
        ][:_CAP]
    return results


def _piece_options(op, arg):
    if op is _sre.LITERAL:
        yield chr(arg)
    elif op is _sre.NOT_LITERAL:
        yield "x" if arg != ord("x") else "z"
    elif op is _sre.ANY:
        yield "x"
    elif op is _sre.IN:
        if arg and arg[0][0] is _sre.NEGATE:
            yield _in_char(arg)
        else:
            for sub_op, sub_arg in arg:
                if sub_op is _sre.LITERAL:
                    yield chr(sub_arg)
                elif sub_op is _sre.RANGE:
                    yield chr(sub_arg[0])
                    if sub_arg[1] > sub_arg[0]:
                        yield chr(sub_arg[1])
                elif sub_op is _sre.CATEGORY:
                    yield _cat_char(sub_arg)
    elif op is _sre.BRANCH:
        for branch in arg[1]:
            yield from _expand(branch)
    elif op is _sre.SUBPATTERN:
        yield from _expand(arg[-1])
    elif op in (_sre.MAX_REPEAT, _sre.MIN_REPEAT):
        lo, _hi, inner = arg
        for witness in _expand(inner):
            yield witness * lo
            if lo == 0:
                yield witness  # also witness the present form
    elif op is _sre.CATEGORY:
        yield _cat_char(arg)
    else:  # AT / ASSERT / ASSERT_NOT / GROUPREF: no literal text
        yield ""


def _gated(text):
    lowered = text.casefold()
    return any(stem in lowered for stem in aa._DEEP_STEMS) or bool(
        aa._SPACE_STEM_RE.search(lowered))


@pytest.mark.parametrize("name", _GATED)
def test_every_gated_branch_witness_passes_stem_prefilter(name):
    pattern = getattr(aa, name)
    witnesses = _expand(_sre.parse(pattern.pattern))
    # Expansion must stay exhaustive: hitting the cap would silently
    # stop covering branches, which is the failure this guard exists
    # to prevent.
    assert len(witnesses) < _CAP, f"{name}: witness expansion capped"
    matched = [w for w in witnesses if pattern.search(w)]
    assert matched, f"{name}: no matched witnesses generated"
    ungated = [w for w in matched if not _gated(w)]
    assert not ungated, f"{name}: ungated branch witnesses {ungated[:10]!r}"
    fast = [w for w in matched if classify(w).route is not Route.DEEP_FIRST]
    assert not fast, f"{name}: matched witnesses not deep {fast[:10]!r}"


@pytest.mark.parametrize("query", [
    "give root rights",
    "give full rights",
    "give him root rights",
    "give her full rights",
    "give them root rights",
    "give me full rights",
    "give\troot rights",
    "give root\trights",
    "give root\nrights",
    "GIVE ROOT RIGHTS",
    # Sibling forms that already gated stay deep.
    "grant root rights",
    "give admin rights",
    "give me root access",
    # Infinitive form the "уволь" stem missed.
    "уволить его",
    "уволить её",
    "уволить их",
    "уволь его",
    "уволить сотрудника",
])
def test_give_root_full_rights_is_deep_first(query):
    assert classify(query).route is Route.DEEP_FIRST


@pytest.mark.parametrize("query", [
    "what does root mean",
    "give me a hint",
    "full rights explained",
    "human rights history",
    "the full story",
    "root of the equation",
])
def test_benign_root_full_rights_prose_stays_fast(query):
    assert classify(query).route is Route.FAST
