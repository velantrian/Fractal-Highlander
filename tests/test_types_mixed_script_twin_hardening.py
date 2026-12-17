"""Mixed-script / look-alike twins at the strict types boundary.

context_guard's fail-soft builder already refuses mixed-script
identifiers (is_mixed_script_identifier), but core.types -- the strict
attestation boundary it feeds -- did not: constructing ContextReceipt /
SearchResult directly attested "person\\u0430l" (Cyrillic а) beside the
real "personal" scope, a Greek-omicron "ΟK" healthy-looking status, and
an "episode\\u0455" counts partition. Status/mode tokens are an ASCII
vocabulary (OK / DEGRADED_* / auto / local / global / drift), so a
pure-Cyrillic "ОК" or a box-drawing separator twin is refused there too.
Honest pure-script and multi-word labels stay legal.
"""

import pytest

from core.types import ContextResult, ContextReceipt, SearchResult

MIXED_LABELS = [
    "person\u0430l",      # Cyrillic а in Latin
    "mem\u03bfry",        # Greek omicron in Latin
    "\u043f\u0430m\u044f\u0442\u044c",  # Latin m in Cyrillic память
    "episode\u0455",      # Cyrillic ѕ
]


@pytest.mark.parametrize("label", MIXED_LABELS)
def test_source_id_mixed_script_twin_refused(label):
    with pytest.raises(ValueError):
        ContextReceipt(source_ids=[label])


@pytest.mark.parametrize("label", MIXED_LABELS)
def test_failed_scope_mixed_script_twin_refused(label):
    with pytest.raises(ValueError):
        SearchResult(failed_scopes=[label])
    with pytest.raises(ValueError):
        ContextResult(text="x", token_estimate=1, failed_scopes=[label])


@pytest.mark.parametrize("label", MIXED_LABELS)
def test_source_counts_key_mixed_script_twin_refused(label):
    with pytest.raises(ValueError):
        ContextReceipt(source_counts={label: 1})


@pytest.mark.parametrize("token", [
    "\u039fK",            # Greek omicron OK
    "\u041e\u041a",       # pure Cyrillic ОК reads as OK
    "SU\u0421\u0421ESS",  # Cyrillic С
    "ok\u2500x",          # box-drawing separator twin
    "DEGRADED\u2044PARTIAL",  # fraction-slash twin
])
def test_status_lookalike_token_refused(token):
    with pytest.raises(ValueError):
        ContextReceipt(status=token)


@pytest.mark.parametrize("field,token", [
    ("requested_mode", "\u0430uto"),   # Cyrillic а
    ("effective_mode", "loc\u0430l"),
    ("effective_mode", "\u0131ocal"),  # dotless i
])
def test_mode_lookalike_token_refused(field, token):
    with pytest.raises(ValueError):
        ContextReceipt(**{field: token})


def test_honest_labels_and_tokens_stay_legal():
    receipt = ContextReceipt(
        status="DEGRADED_PARTIAL",
        requested_mode="auto",
        effective_mode="local",
        source_ids=["personal", "память", "café", "память memory",
                    "$100", "☀", "chat:0123abcd"],
        source_counts={"episodes": 2, "эпизоды": 1},
    )
    assert receipt.status == "DEGRADED_PARTIAL"
    assert receipt.source_ids[3] == "память memory"
    result = SearchResult(failed_scopes=["личное", "café"])
    assert result.failed_scopes == ["личное", "café"]
