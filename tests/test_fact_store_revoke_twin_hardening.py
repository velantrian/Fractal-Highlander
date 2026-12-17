"""FactStore revoke must not attest a twin revocation it did not do.

Probe 2026-12-16: allowed ("log1",), revoke_recipient(..., "logl")
returned True and left "log1" in the audience -- the owner believed
the visually identical recipient was out, the gate still let them
in. Same for l1/I1, O0/00, Cyrillic/Greek homoglyphs and case twins.
Revoke is now skeleton-aware (as erasure): every skeleton-equal
spelling leaves. Grant stays fail-closed: adding a twin spelling of
an existing recipient is refused, never merged.
"""
import pytest

from core.fact_store import FactStore

TWIN_PAIRS = [
    ("l1", "I1"),
    ("O0", "00"),
    ("log1", "logl"),
    ("ace", "асе"),          # Cyrillic а, с, е
    ("B1", "В1"),            # Cyrillic В
    ("H1", "Η1"),            # Greek Η
    ("Wife", "wife"),
    ("data_o", "data_0"),
    ("ace", "ⲁⲥⲉ"),          # Coptic, rare-glyph registry
]


@pytest.mark.parametrize("stored,revoked_as", TWIN_PAIRS)
def test_revoke_twin_spelling_removes_recipient(stored, revoked_as):
    store = FactStore(":memory:")
    store.write_fact("velan", "secret fact",
                     allowed_recipients=(stored, "keeper"), fact_id="F1")
    assert store.revoke_recipient("velan", "F1", revoked_as) is True
    assert store.records("velan")[0].allowed_recipients == ("keeper",)
    store.close()


@pytest.mark.parametrize("stored,granted_as", TWIN_PAIRS)
def test_grant_twin_spelling_refused(stored, granted_as):
    store = FactStore(":memory:")
    store.write_fact("velan", "secret fact",
                     allowed_recipients=(stored,), fact_id="F1")
    with pytest.raises(ValueError):
        store.grant_recipient("velan", "F1", granted_as)
    assert store.records("velan")[0].allowed_recipients == (stored,)
    store.close()


def test_exact_revoke_and_absent_revoke_unchanged():
    store = FactStore(":memory:")
    store.write_fact("velan", "secret fact",
                     allowed_recipients=("wife", "s5"), fact_id="F1")
    assert store.revoke_recipient("velan", "F1", "wife") is True
    assert store.records("velan")[0].allowed_recipients == ("s5",)
    # Absent recipient: idempotent True, audience untouched.
    assert store.revoke_recipient("velan", "F1", "nobody") is True
    assert store.records("velan")[0].allowed_recipients == ("s5",)
    store.close()


def test_distinct_lookalikes_not_revoked():
    # S/5, Z/2, B/8 and multi-glyph rn/m stay distinct by contract.
    store = FactStore(":memory:")
    store.write_fact("velan", "secret fact",
                     allowed_recipients=("s5", "z2", "burn"),
                     fact_id="F1")
    assert store.revoke_recipient("velan", "F1", "55") is True
    assert store.revoke_recipient("velan", "F1", "22") is True
    assert store.revoke_recipient("velan", "F1", "bum") is True
    assert store.records("velan")[0].allowed_recipients == (
        "s5", "z2", "burn")
    store.close()


def test_twin_owner_or_fact_addressing_still_false():
    # Addressing a fact by a twin owner/fact spelling must not reach
    # it: honest False, audience untouched (no false attestation).
    store = FactStore(":memory:")
    store.write_fact("velan", "secret fact",
                     allowed_recipients=("wife",), fact_id="log1")
    assert store.revoke_recipient("veIan", "log1", "wife") is False
    assert store.revoke_recipient("velan", "logl", "wife") is False
    assert store.records("velan")[0].allowed_recipients == ("wife",)
    store.close()
