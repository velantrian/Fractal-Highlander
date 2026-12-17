"""Mark-script words must stay whole everywhere words are split.

Probe 2026-12-16: a bare [^\\W_]+ tokeniser shattered Hindi/Bengali/
Tamil/Thai words (vowel signs are Mn/Mc marks, excluded from \\w)
into fragments.  Consequences by module: erasure_guard hashed
nothing for भाषा/বাংলা/தமிழ் (skeleton under the distinctive
floor), erasure_recovery canonicalised বাংলা to "ব ল" so the
erased token never matched its own resurrection whole,
highlander_agent stems were empty (coverage/search blind), and
verifier extract_critical lost Mn-split "fi\\u0301ve"/"Ma\\u0301rch"
so a split number/month word never reached the critical check.
Fix: central core.text_utils.word_tokens (continuation class from
the distinct Mn/Mc marks present, no script list) plus a
mark-preserving variant beside erasure_guard's unchanged skeleton.
"""
import pytest

from core.erasure_guard import token_hashes
from core.erasure_recovery import TombstoneRegistry, Trace, _canonical, _norm
from core.highlander_agent import _stems
from core.text_utils import word_tokens
from core.verifier import extract_critical

MARK_WORDS = ["भाषा", "বাংলা", "தமிழ்", "हिन्दी", "กินข้าว", "विद्यालय"]


@pytest.mark.parametrize("word", MARK_WORDS)
def test_word_tokens_keeps_mark_words_whole(word):
    assert word_tokens(f"note {word} here") == ["note", word, "here"]


def test_word_tokens_plain_and_digits_unchanged():
    assert word_tokens("hello_world café x9") == ["hello", "world", "café", "x9"]
    assert word_tokens("abc123 def", include_digits=False) == ["abc", "def"]
    assert word_tokens("zorblax-alpha", extra_continuation="-_") == ["zorblax-alpha"]
    # A leading mark starts no token.
    assert word_tokens("\u093eabc") == ["abc"]


@pytest.mark.parametrize("word", MARK_WORDS)
def test_erasure_token_hashes_mark_words(word):
    assert token_hashes(word)
    # The erased word inside a derived copy intersects the tombstone.
    assert set(token_hashes(word)) & set(token_hashes(f"copy {word} inside"))


def test_erasure_skeleton_hashes_unchanged():
    # résumé still folds to the resume skeleton hash (stored
    # tombstones keep matching); the mark twin only adds.
    assert set(token_hashes("resume")) <= set(token_hashes("résumé"))
    assert token_hashes("hello world") == token_hashes("hello world")
    assert len(token_hashes("hello world")) == 2


@pytest.mark.parametrize("word", MARK_WORDS)
def test_erasure_recovery_canonical_whole(word):
    assert _canonical(_norm(word)) == word


def test_tombstone_refuses_mark_word_resurrection():
    reg = TombstoneRegistry()
    reg.erase("t1", distinctive_tokens=("বাংলা",))
    assert reg.admit(Trace("x1", "text", "note বাংলা here")) is False
    assert reg.admit(Trace("x2", "text", "note hello here")) is True


@pytest.mark.parametrize("word", MARK_WORDS)
def test_highlander_agent_stems_mark_words(word):
    assert _stems(word)


def test_verifier_mn_split_number_and_month_words():
    assert extract_critical("fi\u0301ve people").numbers == frozenset({"5"})
    assert extract_critical("Ma\u0301rch 5").dates == frozenset({"month:3"})
    # Honest plain spellings unchanged.
    assert extract_critical("five people").numbers == frozenset({"5"})
    assert extract_critical("пять человек").numbers == frozenset({"5"})
