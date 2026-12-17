"""No-NLI Tier-1 must not attest entity substitution (2026-12-17).

Sonnet audit reproduction: without an NLI checker, the old content-stem
overlap ratio (>= 0.50) confirmed "Bob Jones is the CEO of Acme
Corporation" on an Alice Smith source, Berlin as capital of France on
a Paris source, and aspirin on a penicillin source -- most stems still
matched. No overlap ratio separates paraphrase from a swapped entity,
and even full stem overlap attests role reversal. The deterministic
tier now confirms only extractive answers (source tokens in order,
droppable, never added/substituted/reordered, canon-proved unit /
direction / modality spellings excepted); paraphrase confirmation is
the NLI tier's job, everything else abstains as UNKNOWN.

Also: NFKC rewrote the dose "10\\u00b2 mg" as "102 mg" in
extract_critical, so a plain-number answer confirmed a dose the source
never stated. Non-decimal numeric glyphs are now exact tokens.
"""
import pytest

from core.verifier import (
    HighlanderVerifier, NLIResult, Source, extract_critical)


def verdict(source, answer, verifier=None):
    v = verifier or HighlanderVerifier()
    return v.verify_quote_answer(answer, source, [Source("s1", source)])


SUBSTITUTIONS = [
    # The three audit reproductions.
    ("Alice Smith is the CEO of Acme Corporation.",
     "Bob Jones is the CEO of Acme Corporation."),
    ("Paris is the capital city of France.",
     "Berlin is the capital city of France."),
    ("The patient was prescribed penicillin for the infection.",
     "The patient was prescribed aspirin for the infection."),
    # Same class: city, role reversal, synonym, reordering.
    ("Revenue grew in Berlin during spring.",
     "Revenue grew in Munich during spring."),
    ("Alice hired Bob yesterday.", "Bob hired Alice yesterday."),
    ("Alice Smith is the CEO of Acme Corporation.",
     "Alice Smith leads Acme Corporation."),
    ("Кэш работает в продакшене.", "В продакшене работает кэш."),
    ("The drug reduced mortality in patients.",
     "The drug increased mortality in patients."),
    # Added clause riding on a true extract.
    ("Alice Smith is the CEO of Acme Corporation.",
     "Alice Smith is the CEO of Acme Corporation and owns Berlin."),
]


@pytest.mark.parametrize("source,answer", SUBSTITUTIONS)
def test_no_nli_substitution_abstains(source, answer):
    res = verdict(source, answer)
    assert res.status == "UNKNOWN"
    assert res.verified_source_ids == ()


EXTRACTIVE = [
    ("Alice Smith is the CEO of Acme Corporation.",
     "Alice Smith is the CEO of Acme Corporation."),
    ("Paris is the capital city of France.",
     "Paris is the capital of France."),
    # scope:laboratory (2026-12-17): dropping «лабораторных»
    # widens the claim and now abstains; keep the qualifier.
    ("Neo4j не требуется для лабораторных прогонов.",
     "Neo4j не требуется для лабораторных прогонов"),
    # Canon-proved spellings, matched positionally.
    ("The road is 5 kilometres long.", "The road is 5 km long."),
    ("The price rose to 100 euros in Hamburg.",
     "The price increased to 100 euros in Hamburg."),
    ("Alpha planned the release.", "Alpha is planning the release."),
    ("The budget is €12 for the project.",
     "The budget is 12 euros for the project."),
]


@pytest.mark.parametrize("source,answer", EXTRACTIVE)
def test_extractive_still_confirms(source, answer):
    res = verdict(source, answer)
    assert res.status == "CONFIRMED"
    assert res.verified_source_ids == ("s1",)


def test_weakened_overlap_config_cannot_reopen():
    # min_lexical_overlap is retained for call compatibility; asking
    # for a weak ratio must yield abstention, not a false CONFIRMED.
    v = HighlanderVerifier(min_lexical_overlap=0.1)
    res = verdict(
        "Alice Smith is the CEO of Acme Corporation.",
        "Bob Jones is the CEO of Acme Corporation.", v)
    assert res.status == "UNKNOWN"


def test_nli_tier_still_confirms_paraphrase():
    # Paraphrase confirmation belongs to semantics: with an entailing
    # NLI checker the same synonym answer confirms via Tier 2.
    v = HighlanderVerifier(
        nli_checker=lambda span, ans: NLIResult("entailment", 0.95))
    res = verdict(
        "Alice Smith is the CEO of Acme Corporation.",
        "Alice Smith leads Acme Corporation.", v)
    assert res.status == "CONFIRMED"
    assert res.reason == "OK_VERIFIED_NLI"


def test_agent_union_path_no_substitution():
    # A claim combining two cited sentences must attest no more than
    # the single-source path: the old union stem-ratio (>= 0.5)
    # confirmed a swapped name spanning two sources.
    from core.agent_v6 import CorpusRecord, HostToolbox
    from core.contracts_v6 import (
        AtomicClaim, SearchIndexInput, SubmitVerdictInput)

    recs = [
        CorpusRecord(Source(
            "A", "Alice Smith is the CEO of Acme Corporation."), "A"),
        CorpusRecord(Source(
            "B", "Acme Corporation is based in Berlin."), "B"),
    ]
    tb = HostToolbox(recs)
    hits = tb.search_index(
        SearchIndexInput("Alice Smith CEO Acme Berlin", limit=10)).hits
    ids = {h.src_id for h in hits}
    assert len(ids) == 2
    refs = tuple(f"{sid}:S1" for sid in sorted(ids))
    # Order refs as cited: CEO sentence first, Berlin second. The
    # opaque ids sort by corpus order in this fixture; fall back to
    # trying both orders for the honest claim.
    honest = ("Alice Smith is the CEO of Acme Corporation based in Berlin.")
    swapped = ("Bob Jones is the CEO of Acme Corporation based in Berlin.")
    results = {}
    for label, claim in (("honest", honest), ("swapped", swapped)):
        for ordered in (refs, refs[::-1]):
            out = tb.submit_verdict(SubmitVerdictInput(
                "CONFIRMED", claim,
                (AtomicClaim(claim, "SOURCE", ordered),)))
            results.setdefault(label, []).append(out.accepted)
    assert any(results["honest"])
    assert not any(results["swapped"])


def test_numeric_glyph_is_not_plain_number():
    src = "The dose is 10\u00b2 mg daily."
    assert verdict(src, "The dose is 102 mg daily.").status == "UNKNOWN"
    assert verdict(src, "The dose is 10\u00b2 mg daily.").status == "CONFIRMED"
    assert extract_critical("10\u00b2 mg").numbers != \
        extract_critical("102 mg").numbers
    assert extract_critical("\u00bd litre").numbers != \
        extract_critical("1 litre").numbers
