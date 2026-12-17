"""Triple-prime twins U+2034/U+2037 must join the separator registry.

Probed 2026-12-16 (guardian, twice, identical): IDENTIFIER_SEPARATOR_
LOOKALIKES held U+2032/U+2033/U+2035/U+2036 but not the triple primes
U+2034 (‴) / U+2037 (‷), so "velan<glyph>x" -- visually honest
"velan'''x" -- was accepted raw by 3 of 13 identifier guards:
experience.retrieval._clean_tool_name (NFC-only, registry consumer
with a hole in the registry), experience.models._clean_identifier and
experience.writer._clean_optional(identifier=True) (neither imported
the central registry at all). The other 10 refused only via NFKC
instability (both glyphs NFKC-decompose to three primes).

Fold side: observer._identity_key did not fold either glyph, so the
twin attested a second position beside honest "velan'''x".
search_strategies._edge_identity converged only accidentally, via
NFKC decomposition onto U+2032/U+2035; registering the glyphs without
an explicit override would have folded them onto "-" (the registry
default class) and broken that convergence, so the fold maps them
onto "'''" explicitly. backup_manifest folds separator twins onto
the honest glyph each renders as (prime-separator cycle, probed
2026-12-16), so the triple primes collide with honest "velan'''x"
itself -- a stricter partner than the old dash bucket.

Honest ASCII "velan'''x" stays legal verbatim on all 13 guards.
"""
import pytest

from core.text_utils import IDENTIFIER_SEPARATOR_LOOKALIKES
from core import access_gate as ag
from core import backup_manifest as bm
from core import erasure_scope as es
from core import memory_lifecycle as ml
from core import observer as ob
from core import provenance as pp
from experience import models as em
from experience import retrieval as er
from experience import writer as ew
from knowledge.retrieval import _exact_id
from queries import dedupe as dd
from queries import quality_check as qc
from queries import search_strategies as ss
from api import jobs
from eval import retrieval_eval as rev

TRIPLE_PRIMES = ("\u2034", "\u2037")  # ‴ triple prime, ‷ reversed triple
HONEST = "velan'''x"


def _twin(glyph):
    return f"velan{glyph}x"


@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
def test_triple_primes_in_central_registry(glyph):
    assert glyph in IDENTIFIER_SEPARATOR_LOOKALIKES


def test_honest_apostrophe_not_in_registry():
    assert "'" not in IDENTIFIER_SEPARATOR_LOOKALIKES


# --- all 13 probed guards refuse both glyphs ----------------------------

NONE_GUARDS = [
    ("knowledge._exact_id", _exact_id),
    ("dedupe._clean_id", dd._clean_id),
    ("lifecycle._clean_candidate_uuid", ml._clean_candidate_uuid),
    ("erasure._inert_id", es._inert_id),
    ("experience_retrieval._clean_tool_name", er._clean_tool_name),
    ("quality._clean_label", qc._clean_label),
    ("search._clean_group_id", ss._clean_group_id),
]

RAISE_GUARDS = [
    ("provenance._label(agent)", lambda v: pp._label(v, "agent")),
    ("access._plain_id", lambda v: ag._plain_id(v, "owner_id")),
    ("eval._clean_label", lambda v: rev._clean_label(v, "case_id")),
    ("models._clean_identifier", lambda v: em._clean_identifier(v, "tool")),
    ("writer._clean_optional(id)",
     lambda v: ew._clean_optional(v, identifier=True)),
]

ALL_GUARDS = NONE_GUARDS + RAISE_GUARDS + [
    ("jobs._clean_owner", jobs._clean_owner),
]
assert len(ALL_GUARDS) == 13


@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
@pytest.mark.parametrize("name,guard", NONE_GUARDS,
                         ids=[n for n, _ in NONE_GUARDS])
def test_none_guards_refuse_triple_primes(name, guard, glyph):
    assert guard(_twin(glyph)) is None, name


@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
def test_jobs_owner_refuses_triple_primes(glyph):
    assert jobs._clean_owner(_twin(glyph)) is False


@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
@pytest.mark.parametrize("name,guard", RAISE_GUARDS,
                         ids=[n for n, _ in RAISE_GUARDS])
def test_raise_guards_refuse_triple_primes(name, guard, glyph):
    with pytest.raises(ValueError):
        guard(_twin(glyph))


# models/writer now consult the central registry itself, not only the
# two new glyphs: the dash/prime twins the other guards already
# refused must not mint a parallel tool/identifier here either.
@pytest.mark.parametrize("glyph", ("\u2010", "\u2032", "\u2033", "\u2019"))
def test_models_writer_refuse_registered_separator_twins(glyph):
    with pytest.raises(ValueError):
        em._clean_identifier(_twin(glyph), "tool")
    with pytest.raises(ValueError):
        ew._clean_optional(_twin(glyph), identifier=True)


# Human-readable (non-identifier) writer fields keep typographic text:
# only the identifier path consults the registry.
def test_writer_plain_field_keeps_triple_prime_text():
    assert ew._clean_optional(_twin("\u2034")) == _twin("\u2034")


# --- honest spelling stays legal verbatim on every guard ----------------

@pytest.mark.parametrize("name,guard", ALL_GUARDS,
                         ids=[n for n, _ in ALL_GUARDS])
def test_honest_triple_apostrophe_alive(name, guard):
    assert guard(HONEST) == HONEST, name


# --- fold convergence: observer + search --------------------------------

class _Edge:
    def __init__(self, uuid):
        self.uuid = uuid


@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
def test_observer_identity_key_folds_triple_prime(glyph):
    assert ob._identity_key(_twin(glyph)) == ob._identity_key(HONEST)
    assert ob._identity_key(_twin(glyph)) == "ve1an'''x"


@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
def test_search_edge_identity_folds_triple_prime(glyph):
    # Central twin skeleton also folds l->1 (2026-12-16 twin-scope
    # slice), matching Observer/backup above; collision unchanged.
    assert ss._edge_identity(_Edge(_twin(glyph))) == "ve1an'''x"
    assert ss._edge_identity(_Edge(_twin(glyph))) == \
        ss._edge_identity(_Edge(HONEST))


# --- backup_manifest: no regression --------------------------------------
# Separator twins fold onto the honest glyph each renders as there,
# so a triple-prime path collides with honest "velan'''x" itself
# instead of coexisting as a visual twin; honest folds are unchanged.

@pytest.mark.parametrize("glyph", TRIPLE_PRIMES)
def test_backup_fold_triple_prime_collides_with_honest_apostrophes(glyph):
    assert bm._fold_path(_twin(glyph)) == bm._fold_path(HONEST)


def test_backup_fold_honest_spellings_unchanged():
    assert bm._fold_path(HONEST) == "ve1an'''x"
    assert bm._fold_path("velan---x") == "ve1an---x"
    assert bm._fold_path("velan-x") == "ve1an-x"
