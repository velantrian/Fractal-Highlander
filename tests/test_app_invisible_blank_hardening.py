"""app.py HTTP boundary: invisible/blank twins attested as content/identity.

Probes that failed before (app.py untouched since before the invisible
wave; _require_nonblank only knew whitespace + a Cf list): braille-blank
U+2800 / private-use Co / noncharacter Cn / object-replacement U+FFFC /
Hangul fillers / CGJ / Khmer filler / tag chars / combining-only input
passed as a chat message and remember text; "uuid"+blank minted a
parallel delete target rendering as the honest uuid; "user_chat"+blank
minted a parallel provenance label; an invisible-only FRACTAL_API_TOKEN
attested a configured API; "off"+blank rendered as off yet enabled the
adaptive feature; invisible-only search/entity queries passed strip().
"""

import os

os.environ.setdefault("FRACTAL_API_TOKEN", "test-token-123")

import pytest
from pydantic import ValidationError

import app as app_module
from app import ChatRequest, DeleteRequest, RememberRequest

BLANKS = [
    "\u2800",  # braille blank So
    "\ue000",  # private use Co
    "\ufdd0",  # noncharacter Cn
    "\ufffc",  # object replacement So
    "\u115f", "\u1160",  # Hangul fillers Lo
    "\u034f",  # combining grapheme joiner Mn
    "\u17b4",  # Khmer inherent aq Mn
    "\u3164", "\uffa0",  # Hangul filler / halfwidth filler Lo
    "\u20dd",  # combining enclosing circle Me
    "\ufe0f",  # variation selector-16 Mn
    "\U000e0041",  # tag char Cf
    "\ufff9",  # interlinear annotation Cf
    "\u0301",  # combining acute only Mn
    "\u180b",  # Mongolian variation selector Mn
    "\u200b",  # zero-width space Cf
]


@pytest.mark.parametrize("blank", BLANKS)
def test_invisible_only_chat_and_remember_refused(blank):
    with pytest.raises(ValidationError):
        ChatRequest(message=blank)
    with pytest.raises(ValidationError):
        RememberRequest(text=blank)
    with pytest.raises(ValueError):
        app_module._require_nonblank(blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_delete_uuid_invisible_twin_refused(blank):
    if blank == "\u0301":
        # Combining acute is not a blank: after "3" (no precomposed form)
        # it renders a visible accent, a distinct spelling kept verbatim;
        # alone it has no base and is refused. The NFD twin "cafe\u0301"
        # is refused by the NFKC guard (pinned below).
        assert DeleteRequest(uuid="abc-123" + blank).uuid == "abc-123" + blank
        with pytest.raises(ValidationError):
            DeleteRequest(uuid=blank)
        return
    with pytest.raises(ValidationError):
        DeleteRequest(uuid="abc-123" + blank)
    with pytest.raises(ValidationError):
        DeleteRequest(uuid=blank)


@pytest.mark.parametrize("blank", BLANKS)
def test_source_description_invisible_twin_refused(blank):
    if blank == "\u0301":
        # Same split as the uuid surface: "user_chat\u0301" renders a
        # visible accent on "t" and stays verbatim; alone, refused.
        req = RememberRequest(text="hi", source_description="user_chat" + blank)
        assert req.source_description == "user_chat" + blank
        with pytest.raises(ValidationError):
            RememberRequest(text="hi", source_description=blank)
        return
    with pytest.raises(ValidationError):
        RememberRequest(text="hi", source_description="user_chat" + blank)
    with pytest.raises(ValidationError):
        RememberRequest(text="hi", source_description=blank)


def test_combining_acute_nfd_twin_refused_nfc_kept():
    # "cafe" + U+0301 is the decomposed twin of precomposed "café":
    # refused on both identity surfaces, the NFC spelling kept verbatim.
    with pytest.raises(ValidationError):
        DeleteRequest(uuid="cafe\u0301")
    with pytest.raises(ValidationError):
        RememberRequest(text="hi", source_description="cafe\u0301")
    assert DeleteRequest(uuid="café").uuid == "café"
    req = RememberRequest(text="hi", source_description="café")
    assert req.source_description == "café"


def test_visible_content_kept():
    for text in ["Велан", "café", "❤\ufe0f", "👑", "...", "привет!", " hi "]:
        assert ChatRequest(message=text).message == text
    assert DeleteRequest(uuid=" abc-123 ").uuid == "abc-123"
    assert (
        RememberRequest(text="hi", source_description="my notes").source_description
        == "my notes"
    )


def test_api_token_invisible_fails_closed(monkeypatch):
    monkeypatch.setenv("FRACTAL_API_TOKEN", "\u2800")
    assert app_module._api_token() == ""
    monkeypatch.setenv("FRACTAL_API_TOKEN", "secret\u2800")
    assert app_module._api_token() == ""
    monkeypatch.setenv("FRACTAL_API_TOKEN", "test-token-123")
    assert app_module._api_token() == "test-token-123"


def test_adaptive_flag_dirty_value_fails_closed(monkeypatch):
    monkeypatch.setenv("ADAPTIVE_ANSWER_CHAT", "off\u2800")
    assert app_module._adaptive_enabled() is False
    monkeypatch.setenv("ADAPTIVE_ANSWER_CHAT", "off")
    assert app_module._adaptive_enabled() is False
    monkeypatch.setenv("ADAPTIVE_ANSWER_CHAT", "1")
    assert app_module._adaptive_enabled() is True


def test_clean_identifier_and_label():
    assert app_module._clean_identifier("personal") == "personal"
    assert app_module._clean_identifier("personal\u2800") is None
    assert app_module._clean_identifier("ｐersonal") is None  # fullwidth twin
    assert app_module._clean_identifier("\u2800") is None
    assert app_module._clean_label("my notes") == "my notes"
    assert app_module._clean_label("my\u2800notes") is None
    assert app_module._has_visible("\u2800") is False
    assert app_module._has_visible("\u2800x") is True
