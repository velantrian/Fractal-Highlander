"""Ingest claim/id path-bracket twins.

Probed 2026-12-16: _clean_part/_clean_id refused neither ASCII /\\[]
nor the central IDENTIFIER_PATH_BRACKET_LOOKALIKES registry, while
authorship/erasure_guard/identity refuse both for the same group/user
ids. "personal/x", "[personal]" and all 58 look-alike placements
(fraction slash, lenticular brackets, bracket pieces...) minted claim
namespaces / user ids that render as path or bracket escapes in logs,
URLs and Cypher text, escaping the partition the erasure surface
would later refuse to touch.
"""
import pytest

from core.ingest_atomicity import _clean_id, claim_key
from core.text_utils import IDENTIFIER_PATH_BRACKET_LOOKALIKES

LOOKALIKES = sorted(IDENTIFIER_PATH_BRACKET_LOOKALIKES)


@pytest.mark.parametrize("ch", LOOKALIKES)
def test_claim_group_lookalike_refused(ch):
    with pytest.raises(ValueError):
        claim_key(f"personal{ch}x", "fp1")


@pytest.mark.parametrize("ch", LOOKALIKES)
def test_claim_fingerprint_lookalike_refused(ch):
    with pytest.raises(ValueError):
        claim_key("personal", f"fp{ch}1")


@pytest.mark.parametrize("ch", LOOKALIKES)
def test_clean_id_lookalike_refused(ch):
    with pytest.raises(ValueError):
        _clean_id(f"owner{ch}x", "user_id")


@pytest.mark.parametrize("bad", ["personal/x", "personal\\x",
                                 "[personal]", "personal[x]"])
def test_ascii_path_bracket_refused(bad):
    with pytest.raises(ValueError):
        claim_key(bad, "fp1")
    with pytest.raises(ValueError):
        _clean_id(bad, "user_id")


@pytest.mark.parametrize("good", ["personal", "café", "велан",
                                  "user@example.com", "org.model-v2",
                                  "a|b", "$100", "(owner)", "«owner»"])
def test_honest_ids_stay_legal(good):
    assert claim_key(good, "fp1") == f"{good}:fp1"
    assert _clean_id(good, "user_id") == good
