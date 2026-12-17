"""Mc-virama invisible twins and phantom payloads in provenance migration.

The 7 Mc viramas (plus musical combining stems) render as nothing after a
base letter, so they minted twin uuids/sources and a twin existing
provenance_id falsely reported ALREADY_MIGRATED. Punctuation/math-symbol
identifiers and non-empty uninspectable content attested phantom lineage.
"""

import pytest

from core.provenance_migration import _clean_label, plan_legacy_artifact

VIRAMAS = ["\ua953", "\ua9c0", "\U000111c0", "\U00011235", "\U0001134d",
           "\U000116b6", "\U0001193d", "\U0001d165", "\U0001d16d"]

BASE = {
    "uuid": "ep-1",
    "episode_kind": "chat_summary",
    "content": "real summary",
    "summarized_turns": ["t1", "t2"],
}


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_identifier_refused(virama):
    assert _clean_label("src1" + virama, identifier=True) is None


@pytest.mark.parametrize("virama", VIRAMAS)
def test_virama_twin_source_blocks_plan(virama):
    record = {**BASE, "summarized_turns": ["t1" + virama]}
    assert plan_legacy_artifact(record)["status"] == "BLOCKED_INVALID_SOURCE_IDS"


def test_virama_twin_uuid_blocks_plan():
    record = {**BASE, "uuid": "ep-1\ua9c0"}
    assert plan_legacy_artifact(record)["status"] == "BLOCKED_INVALID_UUID"


def test_virama_twin_existing_provenance_not_already_migrated():
    record = {**BASE, "provenance_id": "prov-1\ua9c0"}
    assert plan_legacy_artifact(record)["status"] == "BLOCKED_INVALID_PROVENANCE"


@pytest.mark.parametrize("phantom", ["$", "+", "=", "...", "---", "///"])
def test_symbol_only_identifier_refused(phantom):
    assert _clean_label(phantom, identifier=True) is None


@pytest.mark.parametrize("content", ["...", "///", "\u0301\u0301",
                                     "\u2800\u3164", "\ua9c0", "$"])
def test_phantom_content_blocks_plan(content):
    record = {**BASE, "content": content}
    assert plan_legacy_artifact(record)["status"] == "BLOCKED_INVALID_RECORD"


@pytest.mark.parametrize("good", ["ep-1", "$100", "©", "☀", "café",
                                  "Велан", "\u0915\u093e"])
def test_visible_identifiers_kept(good):
    assert _clean_label(good, identifier=True) == good


def test_honest_and_empty_content_stay_ready():
    assert plan_legacy_artifact(dict(BASE))["status"] == "READY"
    assert plan_legacy_artifact({**BASE, "content": ""})["status"] == "READY"
    assert plan_legacy_artifact({**BASE, "content": "☀️"})["status"] == "READY"
