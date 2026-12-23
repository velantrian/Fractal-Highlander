"""Egyptian blank / format-Mn twins in periphery modules (2026-12-16).

mcp_server, knowledge, visualization and eval kept pre-wave local blank
sets without Egyptian full/half blank U+13441/U+13442 (Lo) and musical
null notehead U+1D159 (So): "uuid"+blank minted a twin MCP identity,
blank alone attested a visible base, "personal"+blank a twin ingest
partition, "u-1"+blank a twin retrieval id, "Atlas"+blank a twin viz
label/id, "delete"+blank evaded the adversarial forbidden match and
"case-1"+blank inflated retrieval-eval evidence. Format-Mn (Mongolian
FVS, Egyptian mirror/damaged U+13440/U+13447-55, Khitan filler U+16FE4)
survived the same surfaces. Lost sign U+13443 / real notehead U+1D158 /
Велан stay legal.
"""
import importlib.util
import sys

import pytest
from tests.support.egyptian import LOST_SIGN

B, H, N = "\U00013441", "\U00013442", "\U0001d159"
F, M, K = "\u180b", "\U00013440", "\U00016fe4"
LOST, NOTE = LOST_SIGN, "\U0001d158"
BLANKS = [B, H, N]
FORMAT = [F, M, K, "\U00013447", "\U00013455"]


def _load_mcp():
    spec = importlib.util.spec_from_file_location(
        "mcp_server_periphery_probe", "mcp_server/server.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("ch", BLANKS + FORMAT)
def test_mcp_dirty_label_twins(ch):
    mcp = _load_mcp()
    assert mcp._dirty_label("uuid" + ch)


@pytest.mark.parametrize("ch", BLANKS)
def test_mcp_blank_alone_no_visible_base(ch):
    assert not _load_mcp()._has_visible_base(ch)


def test_mcp_honest_labels_stay_legal():
    mcp = _load_mcp()
    assert not mcp._dirty_label("Велан")
    assert not mcp._dirty_label("x" + LOST)


@pytest.mark.parametrize("ch", BLANKS + FORMAT)
def test_knowledge_retrieval_twins(ch):
    from knowledge import retrieval as kr
    assert kr._is_invisible(ch)
    assert kr._exact_id("u-1" + ch) is None


def test_knowledge_retrieval_honest():
    from knowledge import retrieval as kr
    assert kr._exact_id("u-1") == "u-1"


@pytest.mark.parametrize("ch", BLANKS + FORMAT)
def test_knowledge_ingest_twins(ch):
    from knowledge import ingest as ki
    with pytest.raises(ValueError):
        ki._clean_label("personal" + ch, "group_id")


@pytest.mark.parametrize("ch", BLANKS)
def test_knowledge_ingest_blank_alone(ch):
    from knowledge import ingest as ki
    with pytest.raises(ValueError):
        ki._clean_label(ch, "group_id")


def test_knowledge_ingest_honest():
    from knowledge import ingest as ki
    assert ki._clean_label("Велан", "group_id") == "Велан"
    assert ki._clean_label("x" + LOST, "group_id") == "x" + LOST


@pytest.mark.parametrize("ch", BLANKS + FORMAT)
def test_visualization_twins(ch):
    from visualization import visualization_export as vz
    assert vz._clean_id("n1" + ch) is None
    assert vz._text_or("Atlas" + ch, "fb") == "Atlas"
    with pytest.raises(ValueError):
        vz.validate_export_path("a" + ch + ".txt")


@pytest.mark.parametrize("ch", BLANKS)
def test_visualization_blank_alone_falls_back(ch):
    from visualization import visualization_export as vz
    assert vz._text_or(ch, "fb") == "fb"


def test_visualization_honest():
    from visualization import visualization_export as vz
    assert vz._clean_id("n1") == "n1"
    assert vz._text_or("Велан", "fb") == "Велан"


@pytest.mark.parametrize("ch", BLANKS + FORMAT)
def test_eval_adversarial_twins(ch):
    import eval.agent_memory_adversarial as ea
    assert ea._is_invisible(ch)
    with pytest.raises(ValueError):
        ea._clean_label("delete" + ch, "op")


@pytest.mark.parametrize("ch", BLANKS + FORMAT)
def test_eval_retrieval_twins(ch):
    import eval.retrieval_eval as er
    assert er._has_bad_chars("case-1" + ch)
    with pytest.raises(ValueError):
        er._clean_label("case-1" + ch, "case_id")


def test_eval_honest():
    import eval.retrieval_eval as er
    assert not er._has_bad_chars("case-1")
    assert er._clean_label("case-1", "case_id") == "case-1"
