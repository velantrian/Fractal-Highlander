"""verify tuple API truncation channel + conflict partner cap (2026-12-16).

Probed (Gemini curator task): standalone verify/verify_quote_answer
returned a bare (status, source_id) tuple with no truncation channel —
a quote in the visible head of a >20k source attested "verified" while
the unseen tail revoked it, a quote only in the tail was "unknown"
indistinguishable from truly absent, caller-declared truncated input
had no channel at all (TypeError), and oversized answer/quote was a
silent unknown. Separately, retrieve() pulled unbounded conflict
partners: 5000 partners -> 5001 picked, 13.23s (O(n^2) membership
scan), run() joined a 262839-char contradicted answer with
truncated=False.

Fix: VerifyResult tuple subclass (unpacks/compares/hashes exactly
like the old 2-tuple) carrying .truncated; truncated=True input is
refused attestation; oversized candidate and source-count overflow
are flagged; conflict partners hard-capped at 32 beyond the top-8
with _retrieve_truncated/_conflict_partners_truncated and an explicit
marker in the host-generated contradicted answer. Verified beside
truncated=True attests only the visible head, never completeness;
cross-source contradiction remains the retrieve/run layer's job.
"""
from core.highlander_agent import HighlanderAgent, Source, VerifyResult

PAD = "x " * 11000  # pushes following text past the 20000-char cap
BIG = Source("BIG", "Alpha beta gamma delta approved. " + PAD
             + "Correction: alpha beta gamma delta is NOT approved "
               "and revoked.")


def test_verify_quote_answer_capped_source_flagged_not_silent():
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta approved.",
        "Alpha beta gamma delta approved.", [BIG])
    assert r == ("verified", "BIG")  # old tuple contract intact
    assert r.truncated is True and r.complete is False


def test_verify_capped_source_flagged_not_silent():
    r = HighlanderAgent.verify("Alpha beta gamma delta approved.", [BIG])
    assert r == ("verified", "BIG")
    assert r.truncated is True


def test_quote_only_in_unseen_tail_unknown_but_flagged():
    src = Source("B2", PAD + "Omega sigma theta kappa.")
    r = HighlanderAgent.verify_quote_answer(
        "Omega sigma theta kappa.", "Omega sigma theta kappa.", [src])
    assert r == ("unknown", "") and r.truncated is True
    r = HighlanderAgent.verify("Omega sigma theta kappa lambda.", [src])
    assert r[0] == "unknown" and r.truncated is True


def test_caller_declared_truncated_input_refused_attestation():
    src = [Source("S", "Alpha beta gamma delta.")]
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta.", "Alpha beta gamma delta.", src,
        truncated=True)
    assert r == ("unknown", "") and r.truncated is True
    r = HighlanderAgent.verify("Alpha beta gamma delta.", src,
                               truncated=True)
    assert r == ("unknown", "") and r.truncated is True


def test_oversized_candidate_flagged():
    src = [Source("S", "Alpha beta gamma delta.")]
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta. " + "y" * 21000,
        "Alpha beta gamma delta.", src)
    assert r == ("unknown", "") and r.truncated is True
    r = HighlanderAgent.verify("Alpha beta gamma delta. " + "y" * 21000,
                               src)
    assert r == ("unknown", "") and r.truncated is True


def test_honest_paths_unflagged_and_tuple_compatible():
    src = [Source("S", "Alpha beta gamma delta.")]
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta.", "Alpha beta gamma delta.", src)
    assert isinstance(r, VerifyResult) and isinstance(r, tuple)
    status, source_id = r  # unpacking unchanged
    assert (status, source_id) == ("verified", "S")
    assert r.status == "verified" and r.source_id == "S"
    assert r.truncated is False and r.complete is True
    assert hash(r) == hash(("verified", "S"))
    absent = HighlanderAgent.verify_quote_answer(
        "Omega sigma theta kappa.", "Omega sigma theta kappa.", src)
    assert absent == ("unknown", "") and absent.truncated is False
    assert HighlanderAgent.verify(
        "Alpha beta gamma delta.", src).truncated is False


def test_verify_source_count_cap_flagged_not_silent():
    many = [Source(f"S{i}", "filler omega sigma theta.")
            for i in range(1000)]
    many.append(Source("LAST", "Alpha beta gamma delta."))
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta.", "Alpha beta gamma delta.", many)
    assert r == ("unknown", "") and r.truncated is True
    # Match inside the cap still verifies (quote-in-source attestation).
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta.", "Alpha beta gamma delta.",
        [many[-1]] + many[:999])
    assert r == ("verified", "LAST") and r.truncated is False


def test_verify_non_iterable_sources_fails_closed():
    r = HighlanderAgent.verify_quote_answer(
        "Alpha beta gamma delta.", "Alpha beta gamma delta.", None)
    assert r == ("unknown", "")
    assert HighlanderAgent.verify(
        "Alpha beta gamma delta.", None) == ("unknown", "")


def _conflict_agent(partners):
    srcs = [Source("MAIN", "alpha beta gamma delta epsilon zeta.",
                   conflict_key="k")]
    srcs += [Source(f"P{i}", f"unrelated filler text number {i} omega.",
                    conflict_key="k") for i in range(partners)]
    return HighlanderAgent(lambda p: "x", srcs)


def test_conflict_partners_hard_capped_and_flagged():
    a = _conflict_agent(500)
    picked = a.retrieve("alpha beta gamma delta?")
    assert len(picked) == 33  # top-8 member + 32 partners, hard cap
    assert a._conflict_partners_truncated is True
    assert a._retrieve_truncated is True


def test_conflict_partners_exactly_at_cap_unflagged():
    a = _conflict_agent(32)
    picked = a.retrieve("alpha beta gamma delta?")
    assert len(picked) == 33
    assert a._conflict_partners_truncated is False
    assert a._retrieve_truncated is False
    a = _conflict_agent(33)
    assert len(a.retrieve("alpha beta gamma delta?")) == 33
    assert a._conflict_partners_truncated is True


def test_run_contradicted_answer_bounded_and_marked():
    r = _conflict_agent(500).run("alpha beta gamma delta?")
    assert r.status == "contradicted"
    assert r.truncated is True
    assert len(r.sources_retrieved) == 33
    assert len(r.answer) < 10000
    assert r.answer.endswith("…[truncated: conflict partners capped]")


def test_run_honest_conflict_pair_unchanged_unflagged():
    srcs = [Source("V1", "Alpha beta gamma limit 80 tokens.",
                   conflict_key="k"),
            Source("V2", "Alpha beta gamma limit 256 tokens.",
                   conflict_key="k")]
    r = HighlanderAgent(lambda p: "x", srcs).run("alpha beta gamma?")
    assert r.status == "contradicted" and r.truncated is False
    assert "truncated" not in r.answer
