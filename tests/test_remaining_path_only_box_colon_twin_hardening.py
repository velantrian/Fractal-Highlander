"""Remaining path-only identifier surfaces: box/colon separator twins.

Probed 2026-12-16: identity/authorship/config/instance/provenance/
derived/gateway/context/types/dedupe already refused the central
box/block (170) and colon-twin (4) registries, but the remaining
path/bracket-only identifier guards accepted 168/174 of them:
chat_persistence, conversation_buffer, erasure_dry_run, erasure_scope,
highlander_agent, ingest_atomicity (both _clean_part and _clean_id),
late_writes, memory_lifecycle, migrations, observer, persist_outcomes,
provenance_persistence, read_receipts, recall_telemetry and settlement.
"velan"+U+2500+"x" renders as the honest dash/pipe id and
"velan"+U+2236+"x" as the honest colon id while minting a parallel
owner/group/episode/migration/receipt partition that erasure and the
identity cluster call inert -- a write under the twin escapes the real
group's hold, and a receipt/settlement under the twin never matches
the real owner. Honest ASCII punctuation (":"/"-"/"_"/"@"/".") is
exact and visible, so it stays legal (ingest _clean_part keeps its
own ASCII-colon refusal: ":" is the claim_key delimiter there).
"""
import pytest

from core import (
    chat_persistence, conversation_buffer, erasure_dry_run, erasure_scope,
    highlander_agent, ingest_atomicity, late_writes, memory_lifecycle,
    migrations, observer, persist_outcomes, provenance_persistence,
    read_receipts, recall_telemetry, settlement,
)
from core.text_utils import (
    IDENTIFIER_COLON_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

TWINS = sorted(MODEL_SEPARATOR_BOX_LOOKALIKES | IDENTIFIER_COLON_LOOKALIKES)

# Guards that raise on a refused id.
RAISING = [
    lambda v: chat_persistence._require_id(v, "user_id"),
    lambda v: ingest_atomicity._clean_part(v, "group_id"),
    lambda v: ingest_atomicity._clean_id(v, "user_id"),
    lambda v: late_writes._require_id(v, "group_id"),
    observer._plain_id,
    lambda v: provenance_persistence._label(
        v, "provenance_id", identifier=True),
    lambda v: recall_telemetry._clean_id(v, "user_id"),
]
# Guards that return None/False on a refused id.
INERT = [
    conversation_buffer._clean_id,
    erasure_dry_run._inert_id,
    erasure_scope._inert_id,
    highlander_agent._clean_identity,
    memory_lifecycle._clean_candidate_uuid,
    migrations._is_canonical_migration_id,
    persist_outcomes._clean_id,
    read_receipts._clean_id,
    lambda v: settlement._clean_id(v, 512),
]


@pytest.mark.parametrize("twin", TWINS)
def test_raising_guards_refuse_box_colon_twins(twin):
    for guard in RAISING:
        with pytest.raises(ValueError):
            guard(f"velan{twin}x")


@pytest.mark.parametrize("twin", TWINS)
def test_inert_guards_refuse_box_colon_twins(twin):
    for guard in INERT:
        assert guard(f"velan{twin}x") in (None, False)


def test_honest_ids_stay_legal():
    for guard in RAISING + INERT:
        assert guard("velan")
        assert guard("velan-x_1@x.y")
        assert guard("велан")
    # ASCII colon stays legal everywhere except ingest _clean_part,
    # where it is the claim_key delimiter by design.
    for guard in RAISING + INERT:
        if guard is RAISING[1]:
            continue
        assert guard("velan:x")
    with pytest.raises(ValueError):
        ingest_atomicity._clean_part("velan:x", "group_id")
    assert ingest_atomicity.claim_key("velan", "abc") == "velan:abc"
