"""Hostile ``__class__`` must not leak or spoof through core.text_utils.

``isinstance`` consults the instance's ``__class__`` attribute, so a
property raising KeyboardInterrupt/SystemExit/custom BaseException
(secret in the message) escaped verbatim through every classification
in this module -- the foundation most other core modules import --
and a ``__class__=str/int`` spoof crashed base-class reads with a raw
descriptor TypeError (probe HOLES=84/118, 2026-12-17). Classification
is by real type now; honest str/int subclasses still pass and are
read through the base class. Identity guards keep their fail-closed
answers (mixed=True, hash-like=False, entity=None).
"""
import pytest

from core import text_utils as tu

SECRET = "SECRET-TEXT-UTILS-HOSTILE"


class _Boom(BaseException):
    pass


def _hostile(exc_type):
    class H:
        @property
        def __class__(self):
            raise exc_type(SECRET)

    return H()


def _spoof(cls):
    class S:
        @property
        def __class__(self):
            return cls

    return S()


EXCS = [KeyboardInterrupt, SystemExit, RuntimeError, _Boom]

# Entry points that refuse non-str with a clean TypeError.
STR_REFUSERS = [
    tu.fold_seen_lookalikes,
    tu.strip_invisible_glyphs,
    tu.word_tokens,
    tu.word_token_spans,
    tu.normalize_text,
    tu.fingerprint,
    tu.legacy_fingerprint,
    tu.normalize_query,
    tu.normalize_fact,
    tu.truncate_text,
    tu.split_into_paragraphs,
    tu.split_into_semantic_chunks,
    tu.extract_names_from_text,
    tu.is_correction_text,
    tu.redact_credential_text,
    lambda v: tu.truncate_text("hello world", 5, v),
]

INT_REFUSERS = [
    lambda v: tu.truncate_text("hello world", v),
    lambda v: tu.split_into_paragraphs("a b", max_len=v),
    lambda v: tu.split_into_semantic_chunks("a b", max_chunk_size=v),
]


@pytest.mark.parametrize("fn", STR_REFUSERS + INT_REFUSERS)
@pytest.mark.parametrize("exc", EXCS)
def test_hostile_class_refused_cleanly(fn, exc):
    with pytest.raises(TypeError) as caught:
        fn(_hostile(exc))
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("fn", STR_REFUSERS)
def test_str_spoof_refused_cleanly(fn):
    with pytest.raises(TypeError) as caught:
        fn(_spoof(str))
    assert "descriptor" not in str(caught.value)


@pytest.mark.parametrize("fn", INT_REFUSERS)
@pytest.mark.parametrize("cls", [int, bool])
def test_int_spoof_refused_cleanly(fn, cls):
    with pytest.raises(TypeError) as caught:
        fn(_spoof(cls))
    assert "descriptor" not in str(caught.value)


@pytest.mark.parametrize("exc", EXCS)
def test_identity_guards_fail_closed(exc):
    assert tu.has_mixed_confusable_scripts(_hostile(exc)) is True
    assert tu.is_mixed_script_identifier(_hostile(exc)) is True
    assert tu.is_hash_like(_hostile(exc)) is False
    assert tu.normalize_entity_name(_hostile(exc)) is None
    assert tu.chat_user_segment(_hostile(exc)) is None


def test_identity_guards_spoof_fail_closed():
    assert tu.has_mixed_confusable_scripts(_spoof(str)) is True
    assert tu.is_mixed_script_identifier(_spoof(str)) is True
    assert tu.is_hash_like(_spoof(str)) is False
    assert tu.normalize_entity_name(_spoof(str)) is None


@pytest.mark.parametrize("exc", EXCS)
def test_never_raising_helpers_stay_clean(exc, capsys):
    # safe_type_name attests the REAL type name ("H" here, same as the
    # redaction/ladybug hostile slices) -- it never consults __class__,
    # so nothing raises and no secret leaks. Keep the hostile object
    # out of the assert expression itself: on a regression pytest's
    # assertion formatting would repr it, the __class__ property would
    # raise KeyboardInterrupt(SECRET) and abort the whole session
    # instead of reporting one failure (exactly how this test hid:
    # 103 passed before the abort was misread as the file total,
    # while 108 were collected, 2026-12-17).
    name = tu.safe_type_name(_hostile(exc))
    assert name == "H"
    tu.safe_stderr_print(_hostile(exc))  # must not raise or leak
    assert SECRET not in capsys.readouterr().err


def test_honest_subclasses_still_work():
    class MyStr(str):
        pass

    class MyInt(int):
        pass

    assert tu.normalize_text(MyStr("  Hello ")) == "hello"
    assert tu.truncate_text("hello world", MyInt(5)) == "hello..."
    assert tu.is_mixed_script_identifier(MyStr("admin")) is False
    assert tu.normalize_entity_name(MyStr("Velan")) == "velan"
    assert tu.safe_type_name(MyStr) == "MyStr"
    assert tu.safe_type_name(int) == "int"
