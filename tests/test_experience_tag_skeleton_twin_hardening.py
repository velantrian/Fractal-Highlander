"""Capability/permission tag visual twins (probed 2026-12-17).

Tags were deduped exactly in both the model and the writer, so
"she11" attested beside "shell" as a second capability in the
provenance envelope, "Shell"/"shell" double-counted one permission,
and a separator-lookalike tag the model refuses persisted through
the writer under model_construct. Retrieval/search_strategies/
dedupe already key identity by the central skeleton; tags now do
the same. Exact repeats still dedupe, stored tags stay verbatim,
and S/5, rn/m stay distinct.
"""
import pytest
from pydantic import ValidationError

from experience.models import ToolCallProvenance
from experience.writer import _canonical_string_list

TWIN_PAIRS = [
    ["shell", "she11"],
    ["shell", "shel1"],
    ["git", "g1t"],
    ["Shell", "shell"],
    ["read1", "read١"],          # Arabic-Indic digit
    ["read-only", "read─only"],  # box separator
    ["tool", "ｔｏｏｌ"],          # fullwidth
    ["file", "ﬁle"],             # ligature
    ["strasse", "straße"],
    ["read'''only", "read‴only"],  # separator look-alike
]


@pytest.mark.parametrize("tags", TWIN_PAIRS)
def test_writer_refuses_visual_twin_tags(tags):
    with pytest.raises(ValueError):
        _canonical_string_list(tags)


@pytest.mark.parametrize("tags", TWIN_PAIRS)
def test_model_refuses_visual_twin_tags(tags):
    with pytest.raises(ValidationError):
        ToolCallProvenance(capabilities=tags)
    with pytest.raises(ValidationError):
        ToolCallProvenance(permission_scope=tags)


def test_writer_refuses_separator_lookalike_tag_alone():
    # Model already refused this; writer is the last boundary when
    # model_construct bypasses the model.
    with pytest.raises(ValueError):
        _canonical_string_list(["read‴only"])


def test_exact_repeat_still_dedupes():
    assert _canonical_string_list(["read", "read"]) == ["read"]
    assert ToolCallProvenance(
        capabilities=["read", "read"]).capabilities == ["read"]


def test_distinct_tags_stay_distinct():
    tags = ["shell", "git", "s5", "ss", "5hell", "burn", "bum",
            "admin-1", "admin-2"]
    assert sorted(_canonical_string_list(tags)) == sorted(tags)
    assert ToolCallProvenance(capabilities=tags).capabilities == tags
