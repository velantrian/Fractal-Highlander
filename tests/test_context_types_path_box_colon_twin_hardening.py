"""Receipt/types label twins: path/bracket/box/colon look-alikes.

Probed 2026-12-16: core.context_guard._inert_id/_clean_failed_scopes
and core.types._clean_labels/_clean_counts refused invisible/NFKC/
mixed-script twins but kept ASCII / \\ [] plus every central
path/bracket look-alike (58), box/block separator (170) and colon
twin (U+2236/U+A789/U+02F8/U+0589): 230/232 spellings attested.
A receipt could attest source id "ep<U+2044>1" / failed scope
"personal<U+3010>x<U+3011>" rendering as "ep/1" / "personal[x]",
while chat_persistence/erasure refuse the same ids downstream --
the receipt claimed exposure of an identity persistence rejects,
and a twin failed scope never matches the real group it names.
memory_ops._clean_id (the scope producer) refused path/bracket
twins but kept box/colon twins, so the producer and the receipt
disagreed too. Honest ASCII colon/at/dot/pipe/parentheses and
Cyrillic/accented labels stay legal.
"""
import pytest

from core.context_guard import (
    _clean_failed_scopes, _inert_id, build_context_receipt,
)
from core.memory_ops import _clean_id as _memops_clean_id
from core.text_utils import (
    IDENTIFIER_PATH_BRACKET_LOOKALIKES, MODEL_SEPARATOR_BOX_LOOKALIKES,
)
from core.types import ContextReceipt, ContextResult, SearchResult

TWINS = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES
               | MODEL_SEPARATOR_BOX_LOOKALIKES
               | set("/\\[]\u2236\ua789\u02f8\u0589"))


@pytest.mark.parametrize("twin", TWINS)
def test_inert_id_refuses_path_box_colon_twins(twin):
    assert _inert_id("personal" + twin + "x") is None


@pytest.mark.parametrize("twin", TWINS)
def test_types_labels_refuse_path_box_colon_twins(twin):
    bad = "personal" + twin + "x"
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=[bad])
    with pytest.raises(ValueError):
        ContextReceipt(source_counts={bad: 1})
    with pytest.raises(ValueError):
        ContextResult(text="x", token_estimate=1, failed_scopes=[bad])
    with pytest.raises(ValueError):
        SearchResult(failed_scopes=[bad])


def test_failed_scope_twin_degrades_to_unknown_not_healthy():
    # Fail-soft receipt: a twin scope is unnamed failure, never the
    # twin name attested and never a clean OK.
    assert _clean_failed_scopes(["personal\u2044x"]) == ["unknown"]
    ctx = ContextResult(text="x", token_estimate=1)
    object.__setattr__(ctx, "failed_scopes", ["personal\u3010x\u3011"])
    object.__setattr__(ctx, "source_ids", ["ep\u20441", "ep-2"])
    receipt = build_context_receipt(query="q", context=ctx, status="OK")
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.source_ids == ["ep-2"]
    assert "personal" not in receipt.reason


def test_memory_ops_scope_producer_refuses_box_colon_twins():
    for twin in ("\u2502", "\u2588", "\u2236", "\ua789", "\u02f8", "\u0589"):
        with pytest.raises(ValueError):
            _memops_clean_id("personal" + twin + "x", "scope")


def test_honest_labels_stay_legal():
    for label in ("personal", "личное", "café", "chat:0123abcd",
                  "user@example.com", "org.model-v2", "a|b", "$100",
                  "(owner)", "«owner»", "ep-2"):
        assert _inert_id(label) == label
        assert _clean_failed_scopes([label]) == [label]
        assert ContextReceipt(source_ids=[label]).source_ids == [label]
        assert _memops_clean_id(label, "scope") == label
