"""Mc-virama twins + currency phantoms in the entrypoint surfaces.

app / main / simple_chat_agent / queries.search_strategies /
eval.agent_memory_adversarial kept the pre-wave table: the nine Mc
viramas / musical stems were absent from their invisible sets, so
«personal»+virama minted a twin identifier/label/uuid/entity rendering
as the honest spelling, and a bare «$»/«€»/«+» (every S category
counted as a visible base) attested a phantom identity.  Prose stays
prose: «...»/«$» as a chat message or content is still visible text.
"""
import argparse

import pytest

import app as app_module
import main as main_module
import simple_chat_agent as sca
from eval.agent_memory_adversarial import EnvironmentProfile, _clean_label
from queries.search_strategies import _clean_group_id, _one_line

VIRAMAS = "\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6\U0001193d\U0001d165\U0001d16d"
PHANTOMS = ["$", "€", "£", "+", "^", "~", "...", "___"]
HONEST = ["Велан", "café", "$100", "☀", "का", "42", "u-1"]


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_app_virama_twin_refused(v):
    assert app_module._clean_identifier("personal" + v) is None
    assert app_module._clean_label("user chat" + v) is None


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_app_phantom_refused(phantom):
    assert app_module._clean_identifier(phantom) is None
    assert app_module._clean_label(phantom) is None


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_main_entity_virama_twin_refused(v):
    with pytest.raises(argparse.ArgumentTypeError):
        main_module._entity_arg("Велан" + v)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_main_entity_phantom_refused(phantom):
    with pytest.raises(argparse.ArgumentTypeError):
        main_module._entity_arg(phantom)


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_simple_chat_uuid_virama_twin_refused(v):
    assert sca._clean_episode_uuid("episode-1" + v) is None
    assert v not in sca._inert_text("error" + v + " forged")


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_simple_chat_uuid_phantom_refused(phantom):
    assert sca._clean_episode_uuid(phantom) is None


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_search_strategies_virama_twin_refused(v):
    assert _clean_group_id("personal" + v) is None
    assert v not in _one_line("personal" + v)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_search_strategies_phantom_refused(phantom):
    assert _clean_group_id(phantom) is None


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_eval_label_virama_twin_refused(v):
    with pytest.raises(ValueError):
        _clean_label("delete" + v, "operation")
    with pytest.raises(ValueError):
        EnvironmentProfile(environment_id="env", forbidden_operations={"delete" + v})


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_eval_label_phantom_refused(phantom):
    with pytest.raises(ValueError):
        _clean_label(phantom, "operation")


@pytest.mark.parametrize("honest", HONEST)
def test_honest_identity_kept(honest):
    assert app_module._clean_identifier(honest) == honest
    assert app_module._clean_label(honest) == honest
    assert main_module._entity_arg(honest) == honest
    assert sca._clean_episode_uuid(honest) == honest
    assert _clean_group_id(honest) == honest
    assert _clean_label(honest, "operation") == honest.casefold()


def test_prose_punctuation_stays_visible():
    # Identity phantoms are refused above; prose is not identity.
    assert app_module._has_visible("...")
    assert app_module._has_visible("$")
    assert sca._has_visible("...")
    assert app_module.ChatRequest(message="...").message == "..."
