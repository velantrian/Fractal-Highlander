"""Musical combining stems U+1D165/U+1D16D are the same invisible-twin
shape as the seven Mc viramas, but six modules still carried the old
7-glyph set. Identity surfaces were saved by the mixed-script check;
label/prose/strip surfaces were not: a settlement decider twin, a
protected-label fold evasion, a lost provider retry hint (retry goes
early and hammers the provider), split words in L0 replay and a twin
model name in the doctor report all passed verbatim.
"""
import pytest

from core.authorship import _clean_id as authorship_id
from core.conversation_buffer import ConversationBuffer, _clean_id as buffer_id
from core.memory_doctor import _is_clean_model_name, _safe_text as doctor_text
from core.rate_limit_retry import _provider_hint_seconds, _safe_log, _strip_invisible as rate_strip
from core.settlement import _clean_id as settlement_id, _clean_label
from knowledge.retrieval import _exact_id, _fold

STEMS = ["\U0001d165", "\U0001d16d"]


@pytest.mark.parametrize("stem", STEMS)
def test_authorship_identity_refuses_stem_twin(stem):
    with pytest.raises(ValueError):
        authorship_id("owner" + stem, "user_id")
    assert authorship_id("owner", "user_id") == "owner"
    assert authorship_id("Велан", "user_id") == "Велан"


@pytest.mark.parametrize("stem", STEMS)
def test_buffer_partition_and_replay_refuse_stem(stem):
    assert buffer_id("velan" + stem) is None
    assert buffer_id("velan") == "velan"
    buf = ConversationBuffer()
    buf.add_turn("hel" + stem + "lo", "ok")
    contents = [m["content"] for m in buf.get_recent_messages()]
    assert contents[0] == "hello"


@pytest.mark.parametrize("stem", STEMS)
def test_doctor_model_and_report_refuse_stem(stem):
    assert _is_clean_model_name("gpt" + stem) is False
    assert _is_clean_model_name("gpt-4") is True
    assert doctor_text("gpt" + stem) == "gpt?"


@pytest.mark.parametrize("stem", STEMS)
def test_rate_limit_hint_and_log_strip_stem(stem):
    # The stated limit must stay readable: losing it retries early.
    assert _provider_hint_seconds(Exception(f"try again in 5{stem}s")) == 5.0
    assert rate_strip("retry-after" + stem) == "retry-after"
    assert stem not in _safe_log("op" + stem + "name")


@pytest.mark.parametrize("stem", STEMS)
def test_settlement_id_and_label_refuse_stem(stem):
    assert settlement_id("key" + stem, 500) is None
    assert _clean_label("Велан" + stem, 200) is None
    assert _clean_label("Велан", 200) == "Велан"
    assert _clean_label("café", 200) == "café"


@pytest.mark.parametrize("stem", STEMS)
def test_knowledge_id_and_protected_fold_refuse_stem(stem):
    assert _exact_id("doc" + stem) is None
    # Protected label must fold to itself however the stem splits it.
    assert _fold("imports" + stem) == "imports"
    assert _fold("imp" + stem + "orts") == "imports"
    assert _fold("imports") == "imports"
