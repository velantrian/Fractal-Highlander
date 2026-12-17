"""Mc-virama twins + currency phantoms in the non-core identity surfaces.

experience.retrieval / knowledge.ingest / layers.l2_semantic /
visualization kept the pre-wave table: a bare «$»/«€»/«+» (every S
category counted as a visible base) attested a phantom tool name,
knowledge label, L2 entity/id and viz node id, and the nine Mc
viramas / musical stems were absent from their invisible sets, so
«method»+virama minted a twin filter/label/source rendering as the
honest spelling. The writer side (experience.models/writer) already
refuses both; the read/ingest side must mirror it.
"""
import pytest

from experience.retrieval import (
    _bounded_value, _clean_tool_name, _filter_text, _has_visible_base,
)
from knowledge.ingest import _clean_label
from layers.l2_semantic import (
    _clean_entity_name, _clean_id as l2_id, _plain_exact, _render_source,
)
from visualization.visualization_export import _clean_id as viz_id, _text_or

VIRAMAS = "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6\U0001193d\U0001d165\U0001d16d"
PHANTOMS = ["$", "€", "£", "+", "^", "~", "...", "___"]


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_experience_tool_phantom_refused(phantom):
    assert _clean_tool_name(phantom) is None
    assert not _has_visible_base(phantom)
    with pytest.raises(ValueError):
        _filter_text(phantom, "task_type")
    assert _bounded_value(phantom) == ""


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_experience_virama_twin_refused(v):
    assert _clean_tool_name("shell" + v) is None
    with pytest.raises(ValueError):
        _filter_text("method" + v, "task_type")


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_knowledge_label_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _clean_label(phantom, "group_id")
    with pytest.raises(ValueError):
        _clean_label(phantom, "source_description")


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_knowledge_free_label_virama_twin_refused(v):
    # Free labels are exempt from the mixed-script check, so the
    # virama itself must be refused or «chat»+virama twins «chat».
    with pytest.raises(ValueError):
        _clean_label("chat" + v, "source_description")
    with pytest.raises(ValueError):
        _clean_label("Велан" + v, "person_name")


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_l2_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _clean_entity_name(phantom)
    assert l2_id(phantom) == ""
    assert _render_source(phantom) == ""


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_l2_virama_twin_refused(v):
    with pytest.raises(ValueError):
        _clean_entity_name("method" + v)
    assert l2_id("node" + v) == ""
    assert _plain_exact("personal" + v) is None
    assert _plain_exact("owner" + v) is None
    assert _render_source("method" + v) == "method"


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_viz_phantom_refused(phantom):
    assert viz_id(phantom) is None


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_viz_virama_twin_refused(v):
    assert viz_id("1" + v) is None
    assert viz_id(v) is None
    assert _text_or("Admin" + v, "fb") == "Admin"


@pytest.mark.parametrize("legal", ["owner", "velan-1", "$100", "100€", "☀",
                                   "Велан", "café", "का", "42"])
def test_legal_identities_kept(legal):
    assert _clean_tool_name(legal) == legal.casefold()
    assert _filter_text(legal, "task_type") == legal
    assert _bounded_value(legal) == legal
    assert _clean_label(legal, "group_id") == legal
    assert _clean_entity_name(legal) == legal
    assert l2_id(legal) == legal
    assert _plain_exact(legal) == legal
    assert _render_source(legal) == legal
    assert viz_id(legal) == legal
    assert _text_or(legal, "fb") == legal


def test_legal_free_labels_kept():
    assert _clean_label("Проект Velantrim", "source_description")
    assert _clean_label("Велан Velan", "person_name")
    assert _render_source("цена $100 ☀") == "цена $100 ☀"
    assert _text_or("Admin ☀", "fb") == "Admin ☀"
