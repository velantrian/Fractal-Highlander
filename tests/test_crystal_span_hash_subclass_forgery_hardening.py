"""SpanProvenance hash fields must be exact str, like every other field.

A str subclass is caller code: an AlwaysEq source_sha256 made verify()
accept a relabelled source_id (the bound-hash comparison lied), and a
BoomEq source_sha256 leaked KeyboardInterrupt out of verify() instead
of returning False. The hex pattern also accepted a trailing newline
($ matches before it), storing a non-canonical 65-char hash.
"""
import pytest

from core.crystal_titan_mentaury_contracts import (
    SpanProvenance, make_span_provenance,
)

SECRET = "SECRET-XYZ"
HONEST = make_span_provenance("doc", "hello world", 0, 5)


class AlwaysEq(str):
    def __eq__(self, other):
        return True

    __hash__ = str.__hash__


class BoomEq(str):
    def __eq__(self, other):
        raise KeyboardInterrupt(SECRET)

    __hash__ = str.__hash__


class Plain(str):
    pass


def _span(source_id="doc", source_sha256=None, span_sha256=None):
    return SpanProvenance(
        source_id, 0, 5, "hello",
        HONEST.source_sha256 if source_sha256 is None else source_sha256,
        HONEST.span_sha256 if span_sha256 is None else span_sha256)


def test_alwayseq_source_hash_cannot_relabel():
    with pytest.raises(ValueError):
        _span(source_id="other-doc", source_sha256=AlwaysEq("0" * 64))


def test_alwayseq_span_hash_refused():
    with pytest.raises(ValueError):
        _span(span_sha256=AlwaysEq("0" * 64))


def test_boomeq_hashes_fail_closed_without_leak():
    with pytest.raises(ValueError):
        _span(source_sha256=BoomEq(HONEST.source_sha256))
    with pytest.raises(ValueError):
        _span(span_sha256=BoomEq(HONEST.span_sha256))


def test_plain_str_subclass_hashes_refused():
    with pytest.raises(ValueError):
        _span(source_sha256=Plain(HONEST.source_sha256))
    with pytest.raises(ValueError):
        _span(span_sha256=Plain(HONEST.span_sha256))


def test_mutated_hash_field_verify_false_not_leak():
    p = make_span_provenance("doc", "hello world", 0, 5)
    object.__setattr__(p, "source_sha256", BoomEq(HONEST.source_sha256))
    assert p.verify("hello world") is False
    object.__setattr__(p, "source_sha256", AlwaysEq("0" * 64))
    object.__setattr__(p, "source_id", "other-doc")
    assert p.verify("hello world") is False


def test_trailing_newline_hash_refused():
    with pytest.raises(ValueError):
        _span(source_sha256=HONEST.source_sha256 + "\n")


def test_honest_control_unchanged():
    p = make_span_provenance("doc", "hello world", 0, 5)
    assert p.verify("hello world") is True
    assert p.verify("hello worle") is False
    assert _span().verify("hello world") is True
