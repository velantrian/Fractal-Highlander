"""Pin: verifier extractive tier is homoglyph fail-closed (2026-12-17).

Gemini-curator cycle asked for a same-script/cross-script homoglyph
skeleton before the heuristics. Identity-side modules already carry
that skeleton (31 core modules, twin refused, never folded). The
verifier deliberately has NO skeleton: its no-NLI extractive tier
matches tokens verbatim (NFC + casefold only), so a visual twin in
either the answer or the evidence span must NOT attest -- it
abstains. Folding twins here would let respelled evidence confirm a
claim it does not literally contain. These tests pin that contract
so a future skeleton cannot silently turn abstain into pass.
"""
from core.verifier import _is_extractive, normalize_text

CYR_E = "е"   # Cyrillic small ie, twin of Latin e
CYR_A_CAP = "А"   # Cyrillic capital A
CYR_O_CAP = "О"   # Cyrillic capital O, twin of 0/O
GREEK_O = "ο"     # Greek small omicron


def test_honest_extract_still_attests():
    assert _is_extractive(
        "The owner approved the release",
        "The owner approved the release")


def test_cyrillic_twin_in_evidence_does_not_attest():
    assert not _is_extractive(
        "The owner approved the release",
        f"The own{CYR_E}r approved the release")


def test_cyrillic_twin_in_answer_does_not_attest():
    assert not _is_extractive(
        f"The own{CYR_E}r approved the release",
        "The owner approved the release")


def test_capital_twin_entity_does_not_attest():
    assert not _is_extractive("Ace hired Bob", f"{CYR_A_CAP}ce hired Bob")


def test_same_script_l1_twin_does_not_attest():
    assert not _is_extractive("personal account", "persona1 account")


def test_digit_letter_twin_does_not_attest():
    assert not _is_extractive(
        "account 100 tokens", f"account 1{CYR_O_CAP}0 tokens")


def test_greek_twin_does_not_attest():
    assert not _is_extractive(
        "the owner signed", f"the {GREEK_O}wner signed")


def test_normalize_text_keeps_twins_distinct():
    assert normalize_text(f"own{CYR_E}r") != normalize_text("owner")
