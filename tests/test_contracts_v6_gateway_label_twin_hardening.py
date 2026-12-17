"""contracts_v6 labels and gateway labels must not mint visual twins.

contracts_v6._plain_str(label=True) refused invisible/blank glyphs and
NFKC twins but accepted mixed-script homoglyphs ("dоc-1" Cyrillic о),
Cc controls (NUL/newline), U+034F combining grapheme joiner, Ogham
space U+1680, padding and double space -- one real source minted many
opaque SRC ids, owner_scope/task_id got parallel partitions. Gateway
_plain refused those but accepted double space, so "gpt  5" beside
"gpt 5" bypassed a cooldown on the honest spelling. Single space,
pure single-script and bilingual two-word labels stay legal.
"""
import pytest

from core.contracts_v6 import OpaqueIdMap
from core.gateway import ModelPolicy

TWINS = [
    "d\u043ec-1", "doc-1\u034f", "doc-1\u1680", "doc-1\x00",
    "doc-1\nx", "doc-1\tx", " doc-1", "doc-1 ", "doc  1",
    "doc\u2028x", "doc\u2029x", "V\u0435lan",
]


@pytest.mark.parametrize("real", TWINS)
def test_contracts_twin_source_refused(real):
    with pytest.raises(ValueError):
        OpaqueIdMap().register(real)


@pytest.mark.parametrize("real", [
    "doc-1", "doc 1", "caf\u00e9-1", "\u0412\u0435\u043b\u0430\u043d-1",
    "Velan Trim", "chat \u0432\u0435\u043b\u0430\u043d", "$100",
])
def test_contracts_honest_source_kept(real):
    assert OpaqueIdMap().register(real) == "SRC-001"


def test_same_source_same_opaque_id():
    m = OpaqueIdMap()
    assert m.register("doc-1") == m.register("doc-1") == "SRC-001"


def test_gateway_double_space_model_refused():
    with pytest.raises(ValueError):
        ModelPolicy(allow=("gpt 5", "gpt  5"))


def test_gateway_double_space_approver_refused():
    from core.gateway import _plain
    with pytest.raises(ValueError):
        _plain("Velan  Trim", "approver")


@pytest.mark.parametrize("name", ["gpt 5", "gpt-5", "Velan Trim",
                                  "chat \u0432\u0435\u043b\u0430\u043d"])
def test_gateway_honest_label_kept(name):
    from core.gateway import _plain
    assert _plain(name, "label") == name
