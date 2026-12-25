"""Egyptian-blank / format-Mn twins in gateway/provenance/receipts cluster.

Nine modules kept pre-wave local blank sets without Egyptian full/half
blank U+13441/U+13442 (Lo) and musical null notehead U+1D159 (So):
"owner"+blank minted a parallel gateway/provenance/migration/persistence/
receipt/safe-graphiti/settlement/task identity, a blank alone attested a
phantom one, blank-only receipt text counted as delivered, and the
rate-limit stripper left blanks inside "retry-after"+blank. Invisible
format-Mn (Mongolian FVS, Egyptian mirror/damaged, Khitan filler) also
survived rate-limit stripping and safe-graphiti/settlement human labels.
Lost sign U+13443 / real notehead U+1D158 / café / Велан stay legal.
"""
import pytest

from core import (
    gateway,
    provenance,
    provenance_migration as pm,
    provenance_persistence as pp,
    rate_limit_retry as rl,
    read_receipts as rr,
    safe_graphiti as sg,
    settlement as st,
    task_registry as tr,
)
from tests.support.egyptian import LOST_SIGN

BLANKS = ["\U00013441", "\U00013442", "\U0001d159"]
FORMAT_MN = (
    ["\u180b", "\u180c", "\u180d", "\u180f", "\U00013440", "\U00016fe4"]
    + [chr(cp) for cp in range(0x13447, 0x13456)]
)


@pytest.mark.parametrize("glyph", BLANKS)
def test_gateway_twin_and_phantom_refused(glyph):
    with pytest.raises(ValueError):
        gateway._plain("owner" + glyph, "x")
    with pytest.raises(ValueError):
        gateway._plain(glyph, "x")


@pytest.mark.parametrize("glyph", BLANKS)
def test_provenance_twin_and_phantom_refused(glyph):
    with pytest.raises(ValueError):
        provenance._label("velan" + glyph, "agent")
    with pytest.raises(ValueError):
        provenance._label(glyph, "agent")
    assert pm._clean_label("ep-1" + glyph, identifier=True) is None
    assert pm._clean_label(glyph, identifier=True) is None
    with pytest.raises(ValueError):
        pp._label("agent" + glyph, "agent")
    with pytest.raises(ValueError):
        pp._label(glyph, "agent")


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_rate_limit_strips_blank_and_format_mn(glyph):
    assert rl._strip_invisible("retry-after" + glyph) == "retry-after"
    assert rl._is_invisible(glyph)


@pytest.mark.parametrize("glyph", BLANKS)
def test_read_receipts_twin_phantom_and_text_refused(glyph):
    assert rr._clean_id("owner" + glyph) is None
    assert rr._clean_id(glyph) is None
    assert not rr._has_visible_base(glyph)
    assert not rr._has_visible_text(glyph)


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_safe_graphiti_twin_and_phantom_refused(glyph):
    assert sg._clean_str("u1" + glyph, identifier=True) is None
    assert sg._clean_str("Velan" + glyph) is None
    assert sg._clean_str(glyph) is None


@pytest.mark.parametrize("glyph", BLANKS + FORMAT_MN)
def test_settlement_twin_and_phantom_refused(glyph):
    assert st._clean_id("owner" + glyph, 128) is None
    assert st._clean_label("Velan" + glyph, 128) is None
    assert st._clean_label(glyph, 128) is None


@pytest.mark.parametrize("glyph", BLANKS)
def test_task_registry_blank_degrades_not_twins(glyph):
    assert tr._clean_label("verify" + glyph) == "verify_"
    assert tr._clean_label(glyph) == ""


def test_visible_neighbours_stay_legal():
    for value in ["café", "Велан", LOST_SIGN]:
        assert gateway._plain(value, "x") == value
    for value in ["café", "Велан", LOST_SIGN, "\U0001d158"]:
        assert provenance._label(value, "agent") == value
        assert pp._label(value, "agent") == value
        assert rr._clean_id(value) == value
        assert sg._clean_str(value) == value
        assert st._clean_label(value, 128) == value
        assert tr._clean_label(value) == value
    assert rl._strip_invisible("retry-after") == "retry-after"
