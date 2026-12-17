"""U+303F swept into every local blank-glyph copy (2026-12-17).

The centre (core.text_utils._BLANK_RE) gained the ideographic half
fill space, but ~79 modules keep local copies of the blank set, so
"velan<U+303F>" still minted twins beside "velan" in access_gate,
identity, types, instance and model_policy while the sibling U+2800
was refused (probe 5/5 bad).  Every local copy now carries U+303F;
the AST pin below fails if a future copy drifts again.  Honest ids,
names and model spellings stay legal.
"""
import ast
from pathlib import Path

import pytest

from core.access_gate import validate_plain_id
from core.identity import _clean_label as identity_label
from core.instance import _INVISIBLE_BLANKS as instance_blanks
from core.model_policy import is_reasoning_model
from core.types import _clean_labels

B = "\u303f"    # ideographic half fill space
SIB = "\u2800"  # braille blank, in every local copy
ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {"experiments", "tests", ".venv", "__pycache__"}
BLANK_MARKERS = {"\u3164", "\uffa0", "\ufffc", "\u115f"}


def test_access_gate_refuses_half_fill_twin():
    with pytest.raises(ValueError):
        validate_plain_id("velan" + B, "id")
    assert validate_plain_id("velan-1", "id") == "velan-1"


def test_identity_refuses_half_fill_twin():
    with pytest.raises(ValueError):
        identity_label("Velan" + B, "name")
    assert identity_label("Велан", "name") == "Велан"


def test_types_refuses_half_fill_label():
    with pytest.raises(ValueError):
        _clean_labels(["Person" + B], name="labels")
    assert _clean_labels(["Person"], name="labels") == ["Person"]


def test_instance_blank_set_carries_half_fill():
    assert B in instance_blanks
    assert SIB in instance_blanks


def test_model_policy_refuses_half_fill_twin():
    with pytest.raises(ValueError):
        is_reasoning_model("gpt-5" + B)
    assert is_reasoning_model("gpt-5") is True


def test_no_local_blank_copy_drifts_from_centre():
    """Any string constant carrying U+2800 plus another blank marker
    is a local blank-set copy and must also carry U+303F."""
    drifted = []
    for path in sorted(ROOT.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.relative_to(ROOT).parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant)
                    and isinstance(node.value, str)):
                continue
            value = node.value
            if (SIB in value and len(value) > 1
                    and BLANK_MARKERS & set(value) and B not in value):
                drifted.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert drifted == []
