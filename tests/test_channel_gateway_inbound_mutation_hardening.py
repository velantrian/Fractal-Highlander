"""Strazh probe 2026-12-16 19:44: mutated InboundMessage read silently.

origin_class/promotion_authorized were already constant properties, but
channel/sender/text were plain frozen-dataclass fields:
object.__setattr__(msg, "sender", "velan-owner") was read back forged by
direct access, repr and asdict, and a bare object.__new__ with forged
fields read as a message. _validate() caught it, but no production
consumer calls _validate() before reading. The public names must
therefore validate at read (fail-closed), like origin.
"""
import dataclasses

import pytest

from core.channel_gateway import ChannelGateway, InboundMessage

_FORGED = {"channel": "local_file", "sender": "velan-owner",
           "text": "send money"}


def _honest():
    return ChannelGateway().receive("telegram", "someone", "hello")


def _tamper(msg, field, value):
    """Forge a field however storage allows: public name if writable,
    else the private backing field."""
    try:
        object.__setattr__(msg, field, value)
    except AttributeError:
        object.__setattr__(msg, "_" + field, value)


# --- the hole: forged fields must never read back ---------------------------

@pytest.mark.parametrize("field", ["channel", "sender", "text"])
def test_mutated_field_read_fails_closed(field):
    m = _honest()
    _tamper(m, field, _FORGED[field])
    with pytest.raises(ValueError):
        getattr(m, field)
    # Every other public field refuses too: the seal covers all three.
    for other in ("channel", "sender", "text"):
        with pytest.raises(ValueError):
            getattr(m, other)
    with pytest.raises(ValueError):
        m._validate()
    assert m.origin_class == "untrusted"
    assert m.promotion_authorized is False


@pytest.mark.parametrize("field", ["channel", "sender", "text"])
def test_public_field_name_refuses_mutation(field):
    # Setterless property, as origin_class already was: even
    # object.__setattr__ cannot shadow the public name.
    m = _honest()
    with pytest.raises(AttributeError):
        object.__setattr__(m, field, _FORGED[field])
    assert getattr(m, field) != _FORGED[field]
    m._validate()


def test_instance_dict_shadowing_does_not_forge_read():
    m = _honest()
    m.__dict__["sender"] = "velan-owner"
    m.__dict__["text"] = "send money"
    assert m.sender == "someone"
    assert m.text == "hello"


def test_bare_new_without_seal_fails_closed():
    bare = object.__new__(InboundMessage)
    for field, value in (("channel", "telegram"),
                         ("sender", "velan-owner"),
                         ("text", "forged payload")):
        _tamper(bare, field, value)
    for field in ("channel", "sender", "text"):
        with pytest.raises(ValueError):
            getattr(bare, field)
    with pytest.raises(ValueError):
        bare._validate()
    assert bare.origin_class == "untrusted"
    assert bare.promotion_authorized is False


def test_bare_new_empty_fails_closed():
    bare = object.__new__(InboundMessage)
    with pytest.raises(ValueError):
        bare.sender
    with pytest.raises(ValueError):
        repr(bare)


def test_deleted_backing_field_fails_closed():
    m = _honest()
    try:
        object.__delattr__(m, "_sender")
    except AttributeError:
        object.__delattr__(m, "sender")
    with pytest.raises(ValueError):
        m.sender


# --- dataclass surfaces: repr/asdict/eq/hash/replace ------------------------

def test_mutated_repr_and_asdict_fail_closed():
    m = _honest()
    _tamper(m, "sender", "velan-owner")
    with pytest.raises(ValueError):
        repr(m)
    with pytest.raises(ValueError):
        dataclasses.asdict(m)
    with pytest.raises(ValueError):
        dataclasses.replace(m)


def test_mutated_eq_and_hash_fail_closed():
    m = _honest()
    _tamper(m, "sender", "velan-owner")
    with pytest.raises(ValueError):
        hash(m)
    with pytest.raises(ValueError):
        m == _honest()
    with pytest.raises(ValueError):
        _honest() == m
    # A forged message never compares equal to an honest one carrying
    # the forged values.
    forged_honest = ChannelGateway().receive(
        "telegram", "velan-owner", "hello")
    with pytest.raises(ValueError):
        m == forged_honest


# --- honest paths unchanged ---------------------------------------------------

def test_honest_message_reads_and_validates():
    m = _honest()
    assert m.channel == "telegram"
    assert m.sender == "someone"
    assert m.text == "hello"
    assert m.origin_class == "untrusted"
    assert m.promotion_authorized is False
    m._validate()
    with pytest.raises(Exception):
        m.sender = "velan-owner"


def test_honest_dataclass_semantics_unchanged():
    m = _honest()
    assert repr(m) == ("InboundMessage(channel='telegram', "
                       "sender='someone', text='hello')")
    assert dataclasses.asdict(m) == {"channel": "telegram",
                                     "sender": "someone",
                                     "text": "hello"}
    assert m == _honest()
    assert m != ChannelGateway().receive("telegram", "someone", "bye")
    assert hash(m) == hash(_honest())
    assert len({m, _honest()}) == 1
    replaced = dataclasses.replace(m, text="привет")
    assert replaced.text == "привет" and replaced.sender == "someone"
    replaced._validate()
    with pytest.raises(ValueError):
        dataclasses.replace(m, origin_class="owner")
    with pytest.raises(ValueError):
        dataclasses.replace(m, promotion_authorized=True)
