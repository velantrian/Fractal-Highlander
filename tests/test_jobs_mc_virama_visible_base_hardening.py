"""Mc-virama twins and punctuation phantoms at the upload-job boundary.

Probed 2026-12-15: 9 Mc viramas/musical stems minted an invisible
twin owner partition and twin profile/per-chunk keys; "$" (S counted
as a visible base) attested a phantom owner/key; "..." attested a
phantom error/warning; ZWSP/bidi glyphs were stored verbatim in
prose so a reader saw different text than the registry held.
"""
import pytest

from api import jobs

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]


@pytest.fixture(autouse=True)
def _clean():
    jobs._upload_jobs.clear()
    yield
    jobs._upload_jobs.clear()


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_owner_twin_refused(virama):
    assert jobs.create_upload_job("velan" + virama) == ""
    jid = jobs.create_upload_job("velan")
    assert jobs.get_upload_job(jid, owner_id="velan" + virama) is None
    assert jobs.get_upload_job(jid, owner_id="velan") is not None


@pytest.mark.parametrize("phantom", ["$", "+", "=", "...", "---", "___"])
def test_punctuation_symbol_owner_phantom_refused(phantom):
    assert jobs.create_upload_job(phantom) == ""


def test_legitimate_owners_kept():
    for owner in ("velan", "café", "Велан", "किरण", "☀", "$100", "42"):
        assert jobs.create_upload_job(owner) != "", owner


@pytest.mark.parametrize("virama", VIRAMAS)
def test_mc_virama_profile_and_per_chunk_key_twins_refused(virama):
    jid = jobs.create_upload_job("velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", profile={"total" + virama: 1})
    assert not jobs.update_upload_job(
        jid, owner_id="velan",
        timing={"per_chunk": [{"ms" + virama: 1}]})
    assert jobs.update_upload_job(
        jid, owner_id="velan", profile={"total": 1},
        timing={"per_chunk": [{"ms": 1, "note": "chunk ok"}]})


def test_symbol_only_keys_refused_emoji_key_kept():
    jid = jobs.create_upload_job("velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", profile={"$": 1})
    assert jobs.update_upload_job(
        jid, owner_id="velan", profile={"☀️": 1})


@pytest.mark.parametrize("phantom", ["...", "---", "$", "\u200b"])
def test_phantom_error_and_warning_refused(phantom):
    jid = jobs.create_upload_job("velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", error=phantom)
    assert not jobs.update_upload_job(
        jid, owner_id="velan", warnings=[phantom])
    assert not jobs.update_upload_job(
        jid, owner_id="velan",
        timing={"per_chunk": [{"note": phantom}]})


def test_empty_warning_refused_empty_error_is_clearing():
    jid = jobs.create_upload_job("velan")
    assert not jobs.update_upload_job(
        jid, owner_id="velan", warnings=[""])
    assert jobs.update_upload_job(jid, owner_id="velan", error="")


def test_invisible_glyphs_stripped_from_prose_not_stored():
    jid = jobs.create_upload_job("velan")
    assert jobs.update_upload_job(
        jid, owner_id="velan", error="pass\u200bword \u202efailed",
        warnings=["warn\ua9c0ing"], message="ok")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["error"] == "password failed"
    assert job["warnings"] == ["warning"]


def test_finish_phantom_warning_flags_unreadable_not_phantom():
    jid = jobs.create_upload_job("velan")
    assert jobs.finish_upload_job(
        jid, {"completeness": "complete", "warnings": ["..."],
              "chunks": 1, "added": 1, "skipped_existing": 0},
            owner_id="velan")
    job = jobs.get_upload_job(jid, owner_id="velan")
    assert job["stage"] == "done_with_warnings"
    assert job["warnings"] == ["warnings_unreadable"]


def test_valid_id_refuses_virama_and_symbol_phantom():
    assert not jobs._valid_id("abc\ua9c0")
    assert not jobs._valid_id("$")
    assert jobs._valid_id("abc-123")
