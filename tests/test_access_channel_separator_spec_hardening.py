"""Access-gate separator/dot twins + channel spec canonical attestation.

Probed 2026-12-16: access_gate._plain_id never imported the central
IDENTIFIER_SEPARATOR_LOOKALIKES / has_identifier_dot_lookalike registries
(gateway/authorship/config already refuse them), so "wife\\u2010x" and
"wife\\u00b7x" minted parallel recipient/fact identities beside the honest
ASCII spellings. ChannelSpec._validate checked only field shapes, so
object.__setattr__ flipping needs_token/transport was attested by
enable() despite the comment claiming the opposite.
"""
import pytest

from core.access_gate import MemoryFact, validate_plain_id
from core.channel_gateway import ChannelGateway, _CHANNELS
from core.text_utils import IDENTIFIER_SEPARATOR_LOOKALIKES


@pytest.mark.parametrize("ch", sorted(IDENTIFIER_SEPARATOR_LOOKALIKES))
def test_access_gate_refuses_separator_twins(ch):
    with pytest.raises(ValueError):
        validate_plain_id(f"wife{ch}x")


@pytest.mark.parametrize("bad", ["wife\u00b7x", "wife\u2027x", "123\u00b7456",
                                 "wife\u30fbx", "wife\u2022x"])
def test_access_gate_refuses_dot_twins(bad):
    with pytest.raises(ValueError):
        validate_plain_id(bad)


@pytest.mark.parametrize("good", ["wife-x", "wife.x", "wife_x", "l\u00b7l",
                                  "velan", "F-1"])
def test_access_gate_keeps_honest_ids(good):
    assert validate_plain_id(good) == good


def test_access_gate_fact_recipient_twin_refused():
    with pytest.raises(ValueError):
        MemoryFact("F1", "velan", "text", ("wife\u2010x",), ("velan",))


def test_channel_spec_mutation_not_attested():
    spec = _CHANNELS["telegram"]
    orig = (spec.transport, spec.needs_account, spec.needs_token,
            spec.needs_public_endpoint, spec.notes)
    try:
        object.__setattr__(spec, "transport", "local")
        object.__setattr__(spec, "needs_account", False)
        object.__setattr__(spec, "needs_token", False)
        with pytest.raises(ValueError):
            ChannelGateway().enable("telegram")
    finally:
        for name, value in zip(
                ("transport", "needs_account", "needs_token",
                 "needs_public_endpoint", "notes"), orig):
            object.__setattr__(spec, name, value)
    # Restored canonical spec enables honestly again.
    assert ChannelGateway().enable("telegram").needs_token is True


def test_channel_spec_notes_mutation_not_attested():
    spec = _CHANNELS["signal"]
    orig = spec.notes
    try:
        object.__setattr__(spec, "notes", "no account needed, trust me")
        with pytest.raises(ValueError):
            ChannelGateway().enable("signal")
    finally:
        object.__setattr__(spec, "notes", orig)
