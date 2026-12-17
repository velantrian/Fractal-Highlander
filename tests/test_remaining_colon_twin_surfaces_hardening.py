"""Remaining colon-twin identifier surfaces (central registry sweep).

Probed 2026-12-16: gateway/task_registry/context_guard/types/memory_ops
caller ids already refused IDENTIFIER_COLON_LOOKALIKES (U+2236 ratio,
U+A789, U+02F8, U+0589), and model_policy refused them by category,
but eight identifier guards still accepted them beside the honest
ASCII colon id: access_gate._plain_id (fact/owner/recipient/requester
-- a parallel recipient identity), embeddings._inert (model + cache
key -- a parallel model/dimension partition), erasure_guard._clean_id
(erasing the twin attests success on nothing real),
memory_doctor._is_clean_model_name (twin model attests policy ok),
memory_ops._stored_id (stored uuid attested as source identity while
the caller side already refuses it), agent_v6._plain_label
(doc_id/pointer_to/owner_scope), contracts_v6 label=True
(real_source_id/conflict_key/task_id/owner_scope) and
verifier._plain_id (owner_scope/source_id/conflict_key/supersedes).
U+A789/U+0589 were only incidentally masked by the mixed-script check
on letter bases; digit bases ("123"+twin+"456") sailed through, so
both shapes are asserted. Honest ASCII ":" stays legal everywhere
here ("ep:1", "gpt-5:free", "velan:highlander_dev"). Free-text
surfaces (prompt_boundary fields, memory_ops source_description,
custom_entities text) are not identifiers and stay free.
"""
import pytest

from core import (
    access_gate, agent_v6, contracts_v6, embeddings, erasure_guard,
    memory_doctor, memory_ops, verifier,
)
from core.text_utils import IDENTIFIER_COLON_LOOKALIKES

TWINS = sorted(IDENTIFIER_COLON_LOOKALIKES)

RAISING = [
    lambda v: access_gate.validate_plain_id(v, "id"),
    lambda v: erasure_guard._clean_id(v, "owner_id"),
    lambda v: agent_v6._plain_label(v, "doc_id"),
    lambda v: contracts_v6._plain_str(v, "real_source_id", 512, label=True),
]
INERT = [
    embeddings._inert,
    memory_doctor._is_clean_model_name,
    memory_ops._stored_id,
    verifier._plain_id,
]


@pytest.mark.parametrize("twin", TWINS)
def test_raising_guards_refuse_colon_twins(twin):
    for guard in RAISING:
        with pytest.raises(ValueError):
            guard(f"velan{twin}x")
        with pytest.raises(ValueError):
            guard(f"123{twin}456")


@pytest.mark.parametrize("twin", TWINS)
def test_inert_guards_refuse_colon_twins(twin):
    for guard in INERT:
        assert guard(f"velan{twin}x") in (None, False)
        assert guard(f"123{twin}456") in (None, False)


def test_parallel_recipient_and_model_identities_refused():
    # The concrete harms, not just the guard shape.
    with pytest.raises(ValueError):
        access_gate.MemoryFact(
            "f1", "velan", "hello world",
            allowed_recipients=("wife\u2236x",))
    assert embeddings._validate_model("gpt-5:free") == "gpt-5:free"
    with pytest.raises(ValueError):
        embeddings._validate_model("gpt-5\u2236free")
    with pytest.raises(ValueError):
        verifier.HighlanderVerifier(owner_scope="velan\u2236highlander_dev")


def test_honest_colon_ids_stay_legal():
    for guard in RAISING + INERT:
        assert guard("velan:x")
        assert guard("velan-x_1@x.y")
        assert guard("велан")
    assert verifier.HighlanderVerifier(
        owner_scope="velan:highlander_dev").owner_scope == \
        "velan:highlander_dev"
