"""knowledge/retrieval._exact_id must consult every twin registry.

Probed 2026-12-16 19:11 CET (Strazh): _exact_id consulted only
IDENTIFIER_SEPARATOR_LOOKALIKES, so 112 look-alikes from the other
central registries minted a parallel uuid/group_id beside the honest
spelling -- COLON 21/27 accepted, PIPE_BACKSLASH 11/11, DOT 22/34,
PATH_BRACKET 58/58 -- while queries/dedupe._clean_id refused every
one of them.  Honest ASCII / \\ [ ] were likewise legal here and
refused in dedupe and in core.read_receipts._clean_id, the very guard
_exact_id's docstring says it mirrors; no writer path (memory_ops,
dedupe, read_receipts, search) can mint an id containing them, so
accepting them here only attested partitions nothing can create.

Fix at the root: _exact_id refuses the four registries (dot twins via
has_identifier_dot_lookalike, so native-context orthography such as
Catalan "l·l" stays legal) plus honest ASCII / \\ [ ], mirroring
read_receipts/dedupe.  Honest ASCII : | . - _ ' " , stay legal.

Remainder probed 2026-12-16 ~19:21 CET (Strazh): MODEL_SEPARATOR_
BOX_LOOKALIKES (170 box/block glyphs) was still not consulted --
dedupe refused 170/170, _exact_id accepted 166/170 raw (only the 4
glyphs overlapping PATH_BRACKET were refused).  No writer path can
mint a BOX id (dedupe refuses all; literal BOX glyphs in non-test
Python are diagram/decorative separators, never ids), so refusing
the registry here only closes attestation of partitions that cannot
exist.  Same root fix: consult the central registry, no local list.
"""
import pytest

from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_DOT_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    IDENTIFIER_SEPARATOR_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
    has_identifier_dot_lookalike,
)
from knowledge.retrieval import _exact_id
from queries.dedupe import _clean_id as dedupe_clean_id

REGISTRIES = {
    "COLON": IDENTIFIER_COLON_LOOKALIKES,
    "PIPE_BACKSLASH": IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES,
    "DOT": IDENTIFIER_DOT_LOOKALIKES,
    "PATH_BRACKET": IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    "BOX": MODEL_SEPARATOR_BOX_LOOKALIKES,
    # Control: already connected before this fix, must stay refused.
    "SEPARATOR": IDENTIFIER_SEPARATOR_LOOKALIKES,
}

TWIN_CASES = [
    pytest.param(glyph, id=f"{name}-U+{ord(glyph):04X}")
    for name, registry in REGISTRIES.items()
    for glyph in sorted(registry)
]

HONEST_LEGAL = (":", "|", ".", "-", "_", "'", '"', ",")
HONEST_REFUSED = ("/", "\\", "[", "]")


@pytest.mark.parametrize("glyph", TWIN_CASES)
def test_exact_id_refuses_every_registry_twin(glyph):
    assert _exact_id(f"velan{glyph}x") is None


@pytest.mark.parametrize("glyph", TWIN_CASES)
def test_exact_id_agrees_with_dedupe_on_twins(glyph):
    # The asymmetry itself was the hole: retrieval attested the raw
    # twin id that dedupe refused (or, for NFKC twins, folded onto
    # the honest spelling).  Neither guard may keep the raw twin.
    assert dedupe_clean_id(f"velan{glyph}x") != f"velan{glyph}x"
    assert _exact_id(f"velan{glyph}x") is None


@pytest.mark.parametrize("glyph", sorted(IDENTIFIER_DOT_LOOKALIKES),
                         ids=lambda g: f"U+{ord(g):04X}")
def test_dot_twins_refused_outside_native_context(glyph):
    value = f"velan{glyph}x"
    assert has_identifier_dot_lookalike(value)
    assert _exact_id(value) is None


@pytest.mark.parametrize("honest", HONEST_LEGAL)
def test_honest_ascii_separators_stay_legal(honest):
    value = f"velan{honest}x"
    assert _exact_id(value) == value
    assert dedupe_clean_id(value) == value


@pytest.mark.parametrize("honest", HONEST_REFUSED)
def test_honest_path_bracket_ascii_refused_like_siblings(honest):
    # Mirrors read_receipts._clean_id / dedupe._clean_id: an id cannot
    # forge a path or a rendered "[id]" header.
    value = f"velan{honest}x"
    assert dedupe_clean_id(value) is None
    assert _exact_id(value) is None


def test_native_dot_orthography_stays_legal():
    # Dot predicate, not a blanket registry ban: Catalan ela geminada
    # and Greek ano teleia in native context are honest spellings.
    assert _exact_id("l\u00b7l") == "l\u00b7l"
    assert _exact_id("\u03b1\u00b7\u03b2") == "\u03b1\u00b7\u03b2"


def test_plain_ids_unchanged():
    assert _exact_id("velan-1") == "velan-1"
    assert _exact_id("ep:1") == "ep:1"
    assert _exact_id("personal.x") == "personal.x"
