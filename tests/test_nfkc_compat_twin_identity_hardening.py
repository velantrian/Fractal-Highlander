"""NFKC-compatibility twins in identity surfaces that lacked the check.

Gateway/observer-style labels already refuse NFKC twins (fullwidth,
math-bold, circled, parenthesized, ligature, superscript, micro sign):
they render as the plain spelling yet mint a parallel identity beside
it. Six identity cleaners still accepted them verbatim:

- core.agent_v6._plain_label (doc_id / pointer_to / owner_scope)
- core.safe_graphiti._clean_str(identifier=True) (uuid / node_type /
  source / target / relationship_type); human names stay prose
- queries.context_builder._clean_id (group_id / uuids)
- fractal_lab sqlite_meta._clean_label (backend / status ledger)
- eval.retrieval_eval._clean_label (case_id / collections)
- core.task_registry._clean_label (diagnostic category; sanitizer
  convention: twin glyphs degrade to "_", never impersonate)

Refused/degraded, not folded into the identity they imitate (Kelvin
sign already NFC-folds to "K" in the NFC-first cleaners: same identity,
not a twin). Legit spellings stay legal: Cyrillic, composed accents,
visible Mc vowel signs, ß and final sigma (casefold kin, not NFKC
twins -- "straße" and "strasse" are different spellings, not a forgery).
"""
import pytest

from core.agent_v6 import CorpusRecord, _plain_label
from core.safe_graphiti import _clean_str
from core.task_registry import _clean_label as task_label
from eval.retrieval_eval import EvalCase, _clean_label as eval_label
from core.graphrag_policy import RetrievalMode
from fractal_lab.backends.sqlite_meta import _clean_label as lab_label
from queries.context_builder import _clean_id

# (plain, NFKC-compatibility twin) -- unicodedata.normalize("NFKC", twin)
# == plain for every pair.
TWINS = [
    ("personal", "ｐｅｒｓｏｎａｌ"),   # fullwidth
    ("personal", "𝐩ersonal"),       # mathematical bold
    ("personal", "ⓟersonal"),       # circled
    ("personal", "⒫ersonal"),       # parenthesized
    ("file", "ﬁle"),                # ligature
    ("run1", "run¹"),               # superscript one
    ("admin", "ａdmin"),            # one fullwidth letter
    ("μ", "µ"),                     # micro sign vs Greek mu
    ("case-1", "ｃａｓｅ-1"),
    ("ladybug", "ｌadybug"),
]

LEGAL = ["Велан", "café", "straße", "οδος", "क\u093e", "velan:highlander_dev"]


@pytest.mark.parametrize("plain,twin", TWINS)
def test_agent_v6_label_refuses_compat_twin(plain, twin):
    assert _plain_label(plain, "doc_id") == plain
    with pytest.raises(ValueError):
        _plain_label(twin, "doc_id")
    with pytest.raises(ValueError):
        _plain_label(twin, "owner_scope", 256)


@pytest.mark.parametrize("plain,twin", TWINS)
def test_safe_graphiti_identifier_refuses_compat_twin(plain, twin):
    assert _clean_str(plain, identifier=True, compact=True) == plain
    assert _clean_str(twin, identifier=True, compact=True) is None


def test_safe_graphiti_human_name_stays_prose():
    # Names are display prose, not identity: fullwidth stays readable.
    assert _clean_str("ｐｅｒｓｏｎａｌ") == "ｐｅｒｓｏｎａｌ"
    assert _clean_str("Велан") == "Велан"


@pytest.mark.parametrize("plain,twin", TWINS)
def test_context_builder_id_refuses_compat_twin(plain, twin):
    assert _clean_id(plain) == plain
    assert _clean_id(twin) is None


@pytest.mark.parametrize("plain,twin", TWINS)
def test_sqlite_meta_label_refuses_compat_twin(plain, twin):
    assert lab_label(plain, "backend") == plain
    with pytest.raises(ValueError):
        lab_label(twin, "backend")
    with pytest.raises(ValueError):
        lab_label(twin, "status")


@pytest.mark.parametrize("plain,twin", TWINS)
def test_retrieval_eval_label_refuses_compat_twin(plain, twin):
    assert eval_label(plain, "case_id") == plain
    with pytest.raises(ValueError):
        eval_label(twin, "case_id")


def test_retrieval_eval_case_id_twin_refused_at_construction():
    with pytest.raises(ValueError):
        EvalCase("ｃａｓｅ-1", "what themes", RetrievalMode.GLOBAL,
                 ("episodes",))


@pytest.mark.parametrize("twin,expected", [
    ("ⓟersonal", "_ersonal"),
    ("⒫ersonal", "_ersonal"),
    ("run¹", "run_"),
    ("µs", "_s"),
    # Whole-label twin degrades to no visible base: callers fall back
    # to "background-task" instead of attesting a phantom category.
    ("ｐｅｒｓｏｎａｌ", ""),
    ("𝐩ersonal", "_ersonal"),
    ("ﬁle", "_le"),
])
def test_task_registry_twin_glyph_degrades_not_impersonates(twin, expected):
    assert task_label(twin) == expected
    assert task_label("personal") == "personal"


@pytest.mark.parametrize("legal", LEGAL)
def test_legal_spellings_stay_legal(legal):
    assert _plain_label(legal, "doc_id") == legal
    assert _clean_str(legal, identifier=True, compact=True) == legal
    assert _clean_id(legal) == legal
    assert lab_label(legal, "backend") == legal
    assert eval_label(legal, "case_id") == legal
    assert task_label(legal) == legal


def test_decomposed_accent_is_not_a_second_identity():
    # cafe + combining acute renders as café: agent_v6 refuses the twin,
    # NFC-first cleaners fold it to the same identity.
    decomposed = "cafe\u0301"
    with pytest.raises(ValueError):
        _plain_label(decomposed, "doc_id")
    assert _clean_str(decomposed, identifier=True, compact=True) == "café"
    assert lab_label(decomposed, "backend") == "café"
    assert eval_label(decomposed, "case_id") == "café"
    assert _clean_id(decomposed) is None  # exact-id surface: NFC or refuse


def test_kelvin_sign_never_mints_parallel_identity():
    # U+212A: refused where exact, NFC-folded to "K" where NFC-first.
    with pytest.raises(ValueError):
        _plain_label("K", "doc_id")
    assert _clean_id("K") is None
    assert lab_label("K", "backend") == "K"
    assert eval_label("K", "case_id") == "K"
    assert _clean_str("K", identifier=True, compact=True) == "K"


def test_agent_v6_record_doc_id_twin_refused():
    from core.verifier import Source
    source = Source("DOC-1", "Budget is $1.")
    assert CorpusRecord(source=source, doc_id="doc-1").doc_id == "doc-1"
    with pytest.raises(ValueError):
        CorpusRecord(source=source, doc_id="ｄoc-1")
    with pytest.raises(ValueError):
        CorpusRecord(source=source, pointer_to="ｄoc-1")
