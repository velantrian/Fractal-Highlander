"""Instance owner identity and model routing must fail loudly, not silently.

A set-but-empty FRACTAL_USER_ID used to become the default owner, Zl/Zp
separators and Cyrillic/Latin homoglyph mixes minted look-alike owner
ids, and a homoglyph context ("summ\\u0430ry") silently rerouted the
cheap summary model to the expensive chat model.
"""
import pytest

from core.instance import (
    get_instance_user_id,
    require_instance_user_id,
    reset_instance_user_id,
)
from core.model_policy import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_SUMMARY_MODEL,
    default_model_for_context,
    is_reasoning_model,
)


def test_unset_env_uses_default_but_empty_env_refuses(monkeypatch):
    monkeypatch.delenv("FRACTAL_USER_ID", raising=False)
    assert get_instance_user_id() == "velan"
    for value in ("", "   ", "\u00a0"):
        monkeypatch.setenv("FRACTAL_USER_ID", value)
        with pytest.raises(RuntimeError):
            get_instance_user_id()


def test_owner_id_rejects_separators_space_and_homoglyphs(monkeypatch):
    for value in ("ve\u2028lan", "ve\u2029lan", "ve lan", "v\u0435lan",
                  "velan\u200b", "x" * 129):
        monkeypatch.setenv("FRACTAL_USER_ID", value)
        with pytest.raises(RuntimeError):
            get_instance_user_id()


def test_owner_id_pure_scripts_still_work(monkeypatch):
    monkeypatch.setenv("FRACTAL_USER_ID", "owner-1")
    assert require_instance_user_id("owner-1") == "owner-1"
    reset_instance_user_id()  # owner is pinned per process; explicit seam
    monkeypatch.setenv("FRACTAL_USER_ID", "\u0432\u0435\u043b\u0430\u043d")
    assert get_instance_user_id() == "\u0432\u0435\u043b\u0430\u043d"


def test_homoglyph_context_refused_not_rerouted_to_expensive():
    assert default_model_for_context("summary") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("general") == DEFAULT_SUMMARY_MODEL
    assert default_model_for_context("chat") == DEFAULT_CHAT_MODEL
    assert default_model_for_context(None) == DEFAULT_CHAT_MODEL
    for ctx in ("summ\u0430ry", "gen\u0435ral", "x" * 65, "summary\u2028"):
        with pytest.raises(ValueError):
            default_model_for_context(ctx)


def test_model_lookalikes_refused_not_misclassified():
    assert is_reasoning_model("gpt-5.6-terra")
    assert is_reasoning_model("openai/gpt-5.6-terra")
    assert not is_reasoning_model("gpt-50")
    assert not is_reasoning_model("text-embedding-3-small")
    for model in ("gpt\u20115.6", "gpt-5\u20116", "o1\u2011mini",
                  "gpt-\u0435", "x" * 257):
        with pytest.raises(ValueError):
            is_reasoning_model(model)
