"""Planted hostile module globals must not attest or leak (2026-12-17).

core.model_policy consulted plain module globals directly: an
always-True ``__eq__`` planted in ``_REASONING_PREFIXES`` attested
``llama-3`` as a reasoning model, raising ``__eq__``/``__iter__``/
``__contains__`` leaked KeyboardInterrupt+secret, always-True
``__contains__`` registries refused honest foreign names, and a
planted ``DEFAULT_*_MODEL`` object was returned as the model name.
The policy now consults only sealed import-time copies.
"""
import pytest

import core.model_policy as mp

SECRET = "SECRET-LEAK"


class _EqTrue:
    def __eq__(self, other):
        return True

    def __hash__(self):
        return 1


class _EqRaise:
    def __eq__(self, other):
        raise KeyboardInterrupt(SECRET)

    def __hash__(self):
        return 2


class _ContainsTrue:
    def __contains__(self, item):
        return True


class _ContainsRaise:
    def __contains__(self, item):
        raise KeyboardInterrupt(SECRET)


class _IterRaise:
    def __iter__(self):
        raise KeyboardInterrupt(SECRET)


class _BoolRaise:
    def __bool__(self):
        raise KeyboardInterrupt(SECRET)


@pytest.mark.parametrize("planted", [(_EqTrue(),), (_EqRaise(),), _IterRaise(), "gpt-5"])
def test_planted_reasoning_prefixes_do_not_attest_or_leak(monkeypatch, planted):
    monkeypatch.setattr(mp, "_REASONING_PREFIXES", planted)
    assert mp.is_reasoning_model("llama-3") is False
    assert mp.is_reasoning_model("gpt-5.6-terra") is True


@pytest.mark.parametrize(
    "attr",
    ["_SMALLCAP_TWINS", "_MC_VIRAMAS",
     "IDENTIFIER_PIPE_BACKSLASH_LOOKALIKES",
     "IDENTIFIER_SEPARATOR_LOOKALIKES",
     "MODEL_SEPARATOR_BOX_LOOKALIKES"],
)
@pytest.mark.parametrize("planted", [_ContainsTrue(), _ContainsRaise()])
def test_planted_registries_do_not_refuse_or_leak(monkeypatch, attr, planted):
    monkeypatch.setattr(mp, attr, planted)
    # Honest foreign name stays legal and non-reasoning.
    assert mp.is_reasoning_model("модель-1") is False


@pytest.mark.parametrize("attr", ["_O_TWINS", "_FIVE_TWINS", "_O_DIGIT_TWINS"])
@pytest.mark.parametrize("planted", [_ContainsTrue(), _ContainsRaise()])
def test_planted_twin_strings_do_not_attest_or_leak(monkeypatch, attr, planted):
    monkeypatch.setattr(mp, attr, planted)
    assert mp.is_reasoning_model("llama-3") is False
    assert mp.is_reasoning_model("o3") is True


@pytest.mark.parametrize("planted", [_EqTrue(), _BoolRaise(), None, 42])
def test_planted_defaults_are_not_returned(monkeypatch, planted):
    monkeypatch.setattr(mp, "DEFAULT_SUMMARY_MODEL", planted)
    monkeypatch.setattr(mp, "DEFAULT_CHAT_MODEL", planted)
    summary = mp.default_model_for_context("summary")
    chat = mp.default_model_for_context("chat")
    assert type(summary) is str and summary == "gpt-5.6-luna"
    assert type(chat) is str and chat == "gpt-5.6-terra"


def test_honest_controls_still_hold():
    assert mp.is_reasoning_model("gpt-5.6-terra") is True
    assert mp.is_reasoning_model("o3-mini") is True
    assert mp.is_reasoning_model("llama-3") is False
    assert mp.default_model_for_context("general") == "gpt-5.6-luna"
    assert mp.default_model_for_context(None) == "gpt-5.6-terra"
