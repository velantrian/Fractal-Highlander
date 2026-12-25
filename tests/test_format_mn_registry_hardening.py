"""Format-Mn twins (Mongolian FVS, Egyptian mirror/damaged, Khitan
filler) render as nothing yet carry Mn category, so category checks
miss them.  Probed 2026-12-16: provenance_migration._clean_label and
derived_graph._label accepted "Atlas"+Mn as a twin label beside the
honest one, observer._plain kept Egyptian/Khitan Mn splitting a word,
conversation_buffer replay kept every format-Mn, and
provenance._has_invisible reported them visible (its label was saved
only incidentally by the mixed-script check).  Lost sign U+13443 and
ordinary text stay legal.  The canonical set lives in
core.text_utils.FORMAT_MN_GLYPHS; a drift guard keeps every local
blank/invisible set carrying the Egyptian blank tail.
"""
import pathlib

import pytest

from core import conversation_buffer as cb
from core import derived_graph as dg
from core import observer as ob
from core import provenance as pv
from core import provenance_migration as pm
from core.text_utils import FORMAT_MN_GLYPHS
from tests.support.egyptian import LOST_SIGN

FORMAT_MN = ["\u180b", "\u180c", "\u180d", "\u180f",
             "\U00013440", "\U00013447", "\U00013455", "\U00016fe4"]


def test_canonical_registry_exact():
    assert FORMAT_MN_GLYPHS == frozenset(FORMAT_MN) | frozenset(
        chr(cp) for cp in range(0x13447, 0x13456))
    assert LOST_SIGN not in FORMAT_MN_GLYPHS


@pytest.mark.parametrize("glyph", FORMAT_MN)
def test_provenance_has_invisible(glyph):
    assert pv._has_invisible("a" + glyph + "b")
    with pytest.raises(ValueError):
        pv._label("Atlas" + glyph, "agent")


@pytest.mark.parametrize("glyph", FORMAT_MN)
def test_provenance_migration_label_refused(glyph):
    assert pm._clean_label("Atlas" + glyph) is None
    assert pm._clean_label("ep-1" + glyph, identifier=True) is None


@pytest.mark.parametrize("glyph", FORMAT_MN)
def test_derived_graph_label_refused(glyph):
    assert dg._has_invisible("node" + glyph)
    with pytest.raises(ValueError):
        dg._label("Atlas" + glyph, "node")


@pytest.mark.parametrize("glyph", FORMAT_MN)
def test_observer_plain_refused(glyph):
    with pytest.raises(ValueError):
        ob._plain("hel" + glyph + "lo")


@pytest.mark.parametrize("glyph", FORMAT_MN)
def test_conversation_buffer_strips_and_refuses_id(glyph):
    assert cb._strip_invisible("hel" + glyph + "lo") == "hello"
    assert cb._clean_id("velan" + glyph) is None


def test_lost_sign_and_plain_text_stay_legal():
    assert not pv._has_invisible("Atlas" + LOST_SIGN)
    assert pm._clean_label("Atlas" + LOST_SIGN) == "Atlas" + LOST_SIGN
    assert dg._label("Atlas" + LOST_SIGN, "node") == "Atlas" + LOST_SIGN
    assert ob._plain("hel" + LOST_SIGN + "lo") == "hel" + LOST_SIGN + "lo"
    assert cb._strip_invisible("Велан café") == "Велан café"


def test_no_local_blank_set_drifts_from_egyptian_tail():
    root = pathlib.Path(__file__).resolve().parent.parent
    offenders = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(("tests/", "experiments/", ".venv/", "venv/")) \
                or "__pycache__" in rel or "site-packages" in rel:
            continue  # a local venv is not project code (pytest's own
            # _pytest/doctest.py carries a _BLANK name and false-failed)
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "_BLANK" not in text and "_INVISIBLE" not in text:
            continue
        low = text.lower()
        if "strip_invisible_glyphs" in text and "_blank_glyphs" not in low \
                and "_invisible_blanks" not in low:
            continue  # delegates to the centre
        missing = [cp for cp in ("13441", "13442", "1d159")
                   if cp not in low]
        if missing:
            offenders.append(f"{rel}: missing {missing}")
    assert offenders == []
