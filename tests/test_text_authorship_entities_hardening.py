"""DK/DL: dirty types and invisible-unicode identity forgery."""
import pytest
from pydantic import ValidationError

from core import text_utils as t
from core.authorship import _clean_id
from core.custom_entities import ProjectEntity, TeamEntity


def test_surrogate_does_not_crash_fingerprint():
    assert len(t.fingerprint("a\ud800b")) == 64
    assert len(t.legacy_fingerprint("a\ud800b")) == 64
    assert t.normalize_text("a\ud800b") == "a\ufffdb"


def test_non_string_text_is_type_error_not_attribute_error():
    for fn in (t.normalize_text, t.normalize_query, t.normalize_fact,
               t.split_into_paragraphs, t.split_into_semantic_chunks,
               t.extract_names_from_text, t.is_correction_text):
        with pytest.raises(TypeError):
            fn(None)
    assert t.is_hash_like(123) is False
    assert t.is_hash_like(None) is True
    assert t.normalize_entity_name(123) is None
    assert t.truncate_text(None) == ""


def test_bool_and_float_lengths_rejected():
    with pytest.raises(TypeError):
        t.truncate_text("hello world", True)
    with pytest.raises(TypeError):
        t.truncate_text("hello world", 2.5)
    with pytest.raises(TypeError):
        t.truncate_text("hello world", 3, suffix=123)
    with pytest.raises(TypeError):
        t.split_into_paragraphs("x" * 10, True, 0)
    with pytest.raises(TypeError):
        t.split_into_paragraphs("x" * 10, 5, 1.5)
    with pytest.raises(TypeError):
        t.split_into_semantic_chunks("x" * 100, 50.5, 10)


def test_invisible_variants_normalize_to_one_entity():
    assert t.normalize_entity_name("Vel\u200ban") == "velan"
    assert t.normalize_entity_name("Velan\u202e") == "velan"
    assert t.normalize_query("Vel\u200ban") == "velan"


def test_authorship_id_rejects_invisible_forgery():
    for bad in ("user\u202eadmin", "user\u200b1", "u\ud800", "u\x7f1"):
        with pytest.raises(ValueError):
            _clean_id(bad, "user_id")
    assert _clean_id(" owner-1 ", "user_id") == "owner-1"


def test_custom_entities_dedupe_invisible_twins():
    project = ProjectEntity(
        name="X\u202e", components=["Velan", "Vel\u200ban", "Ｖelan"])
    assert project.name == "X"
    assert project.components == ["Velan"]
    team = TeamEntity(team_name="T", members=["A\u200b", "A"], focus="f")
    assert team.members == ["A"]
    with pytest.raises(ValidationError):
        ProjectEntity(name="\u200b\u202e")
