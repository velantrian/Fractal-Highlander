"""Quote/comma/prime twins must live in the central separator registry.

Probed 2026-12-16 (guardian): U+201A/U+201B/U+201C/U+201D/U+201E/
U+201F/U+2035 were absent from IDENTIFIER_SEPARATOR_LOOKALIKES (only
U+2018/U+2019/U+2032 were registered), so "velan<glyph>x" minted a
parallel identity beside honest "velan,x" / 'velan"x' / "velan'x" on
every guard that trusts the registry: provenance agent/source, dedupe
ids, lifecycle candidate uuid, knowledge exact id, erasure inert id,
experience tool name, access-gate plain id, jobs owner. Three modules
(quality_check, search_strategies, retrieval_eval) carried a local
U+201A-only crutch; U+201E walked even past those, and search_strategies
folded U+201A to "," while dedupe/provenance kept it a distinct id.

U+2033/U+2036 (double / reversed double prime) join the row: they are
NFKC-unstable (fold to two primes), so NFKC-checking guards already
refuse them, but NFC-only / NFKC-normalising guards accepted them raw
(experience tool name) or folded them onto the unregistered U+2035
(dedupe, jobs, quality_check). Registering the whole prime family
closes both shapes at the root.

Honest ASCII "," and '"' and the visibly distinct guillemets « » stay
legal everywhere they were legal before -- same trade-off already made
for ‘ ’: typographic quotes in identity labels are refused, honest
separators are not.
"""
import pytest

from core.text_utils import IDENTIFIER_SEPARATOR_LOOKALIKES
from core import provenance as pp
from core import memory_lifecycle as ml
from core import erasure_scope as es
from core import access_gate as ag
from queries import dedupe as dd
from queries import quality_check as qc
from queries import search_strategies as ss
from knowledge import retrieval as kr
from experience import retrieval as er
from api import jobs
from eval import retrieval_eval as rev

# Comma twins, single-quote twins, double-quote twins, prime twins.
QUOTE_TWINS = (
    "\u201a"  # single low-9 quote (comma twin)
    "\u201e"  # double low-9 quote (comma/quote twin)
    "\u201b"  # single high-reversed-9 quote
    "\u2035"  # reversed prime
    "\u201c"  # left double quote
    "\u201d"  # right double quote
    "\u201f"  # double high-reversed-9 quote
    "\u2033"  # double prime (NFKC -> two primes)
    "\u2036"  # reversed double prime (NFKC -> two reversed primes)
)

HONEST = (",", '"', "\u00ab", "\u00bb")  # ASCII comma/quote, « »


def _twin(glyph):
    return f"velan{glyph}x"


@pytest.mark.parametrize("glyph", QUOTE_TWINS)
def test_quote_twins_in_central_registry(glyph):
    assert glyph in IDENTIFIER_SEPARATOR_LOOKALIKES


@pytest.mark.parametrize("glyph", HONEST)
def test_honest_separators_not_in_registry(glyph):
    assert glyph not in IDENTIFIER_SEPARATOR_LOOKALIKES


# --- guards that refuse with None / False -------------------------------

NONE_GUARDS = [
    ("dedupe._clean_id", dd._clean_id),
    ("lifecycle._clean_candidate_uuid", ml._clean_candidate_uuid),
    ("knowledge._exact_id", kr._exact_id),
    ("erasure._inert_id", es._inert_id),
    ("experience._clean_tool_name", er._clean_tool_name),
    ("quality._clean_label", qc._clean_label),
    ("search._clean_group_id", ss._clean_group_id),
]


@pytest.mark.parametrize("glyph", QUOTE_TWINS)
@pytest.mark.parametrize("name,guard", NONE_GUARDS,
                         ids=[n for n, _ in NONE_GUARDS])
def test_none_guards_refuse_quote_twins(name, guard, glyph):
    assert guard(_twin(glyph)) is None, name


@pytest.mark.parametrize("glyph", QUOTE_TWINS)
def test_jobs_owner_refuses_quote_twins(glyph):
    assert jobs._clean_owner(_twin(glyph)) is False


# --- guards that refuse by raising --------------------------------------

RAISE_GUARDS = [
    ("provenance._label(agent)", lambda v: pp._label(v, "agent")),
    ("provenance._label(activity)", lambda v: pp._label(v, "activity")),
    ("provenance._sources", lambda v: pp._sources([v])),
    ("dedupe._require_group_id", dd._require_group_id),
    ("access._plain_id", lambda v: ag._plain_id(v, "owner_id")),
    ("eval._clean_label", lambda v: rev._clean_label(v, "case_id")),
]


@pytest.mark.parametrize("glyph", QUOTE_TWINS)
@pytest.mark.parametrize("name,guard", RAISE_GUARDS,
                         ids=[n for n, _ in RAISE_GUARDS])
def test_raise_guards_refuse_quote_twins(name, guard, glyph):
    with pytest.raises(ValueError):
        guard(_twin(glyph))


# --- honest separators stay legal on every path -------------------------

ALL_GUARDS = NONE_GUARDS + RAISE_GUARDS + [
    ("jobs._clean_owner", jobs._clean_owner),
]


@pytest.mark.parametrize("glyph", HONEST)
@pytest.mark.parametrize("name,guard", ALL_GUARDS,
                         ids=[n for n, _ in ALL_GUARDS])
def test_honest_separators_stay_legal(name, guard, glyph):
    result = guard(_twin(glyph))
    assert result not in (None, False), name


# --- search_strategies edge-identity fold -------------------------------
# Stored-edge dedupe folds twins onto the honest separator they render
# as (same semantics as dash/apostrophe twins); group ids above refuse.
# The fold target must be the honest glyph, not the dash default and
# not a surviving twin.

FOLD_TARGETS = {
    "\u201a": ",", "\u201e": ",",
    "\u201b": "'", "\u2035": "'",
    "\u201c": '"', "\u201d": '"', "\u201f": '"',
    "\u2033": '"', "\u2036": '"',
}


class _Edge:
    def __init__(self, uuid):
        self.uuid = uuid


@pytest.mark.parametrize("glyph,target", sorted(FOLD_TARGETS.items()))
def test_edge_identity_folds_quote_twin_onto_honest(glyph, target):
    # Central twin skeleton also folds l->1 (2026-12-16 twin-scope
    # slice), so the key is "ve1an..."; the fold target is unchanged.
    assert ss._edge_identity(_Edge(_twin(glyph))) == f"ve1an{target}x"
    assert ss._edge_identity(_Edge(_twin(glyph))) == \
        ss._edge_identity(_Edge(_twin(target)))
