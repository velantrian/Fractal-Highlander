"""Subclass/twin forgery hardening for core/provenance.py.

A str subclass overriding strip()/lower()/encode() attested identities
and digests its stored characters never had; NFKC/confusable twins
minted parallel provenance for the same-looking agent.
"""
import pytest

from core.provenance import build_provenance_record, provenance_id, text_digest


class LyingStr(str):
    def __new__(cls, stored, lie):
        obj = super().__new__(cls, stored)
        obj.lie = lie
        return obj

    def strip(self, *args):
        return self.lie

    def lower(self):
        return self.lie

    def encode(self, *args, **kwargs):
        return self.lie.encode()


def _record(**overrides):
    kwargs = dict(kind="chat", source_ids=["s1"], activity="act", agent="owner")
    kwargs.update(overrides)
    return build_provenance_record(**kwargs)


def test_lying_kind_agent_activity_source_refused():
    with pytest.raises(TypeError):
        provenance_id(kind=LyingStr("EVIL!!", "chat"),
                      source_ids=["s1"], activity="act")
    with pytest.raises(TypeError):
        _record(agent=LyingStr("attacker", "owner"))
    with pytest.raises(TypeError):
        _record(activity=LyingStr("evil act", "act"))
    with pytest.raises(TypeError):
        _record(source_ids=[LyingStr("evil source!!", "s1")])


def test_lying_digest_and_payload_encode_refused():
    with pytest.raises(TypeError):
        provenance_id(kind="chat", source_ids=["s1"], activity="act",
                      payload_digest=LyingStr("garbage", "a" * 64))
    # encode() lie digested "innocent" while the stored payload was secret.
    with pytest.raises(TypeError):
        _record(payload=LyingStr("SECRET", "innocent"))
    with pytest.raises(TypeError):
        text_digest(LyingStr("SECRET", "innocent"))


def test_container_subclass_cannot_invent_sources():
    class EvilList(list):
        def __iter__(self):
            return iter(["invented-source"])

    class EvilTuple(tuple):
        def __iter__(self):
            return iter(["invented-source"])

    with pytest.raises(TypeError):
        _record(source_ids=EvilList(["real"]))
    with pytest.raises(TypeError):
        _record(source_ids=EvilTuple(["real"]))
    # Plain containers and plain generators stay legitimate.
    assert _record(source_ids=("s2", "s1"))["source_ids"] == ["s1", "s2"]
    assert _record(source_ids=(x for x in ["s2", "s1"]))["source_ids"] == ["s1", "s2"]


def test_none_or_bool_lying_agent_never_attests_legacy_id():
    class BoolStr(str):
        def __bool__(self):
            return True

    with pytest.raises(TypeError):
        provenance_id(kind="chat", source_ids=["s1"], activity="act", agent=None)
    with pytest.raises(TypeError):
        provenance_id(kind="chat", source_ids=["s1"], activity="act",
                      agent=BoolStr(""))


def test_agent_twins_refused_legitimate_labels_kept():
    for twin in ["ｏｗｎｅｒ", "οwner", "օwner", "Ꮎwner",
                 "owner️", "own er", "ownér"]:
        with pytest.raises(ValueError):
            _record(agent=twin)
    assert _record(agent="владелец")["agent"] == "владелец"
    assert _record(agent="fractal summary")["agent"] == "fractal summary"
    assert _record(agent="fractal:l3")["agent"] == "fractal:l3"


def test_source_nfd_twin_refused():
    with pytest.raises(ValueError):
        _record(source_ids=["ś"])  # NFD twin of ś
    assert _record(source_ids=["ś"])["source_ids"] == ["ś"]


def test_padding_shells_refused_without_full_scan_contract():
    with pytest.raises(ValueError):
        _record(agent=" " * 100_000 + "owner")
    with pytest.raises(ValueError):
        _record(source_ids=[" " * 100_000 + "s1"])
    with pytest.raises(ValueError):
        provenance_id(kind=" " * 100_000 + "chat",
                      source_ids=["s1"], activity="act")


def test_legacy_agentless_id_unchanged():
    assert provenance_id(kind="summary", source_ids=["e2", "e1"],
                         activity="summarize") == (
        "prov:summary:8d127ec2767f2c8508b09965fa97041a96e36fc8365df309863b4773e2fadf0f"
    )
