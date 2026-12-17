"""Visual-twin model/host identities in gateway (probed 2026-12-16).

casefold alone let l1/I1, O0/00, all-Cyrillic асе/ace attest as two
models in one allow list, and a cooldown on the honest spelling did
not bind its twin. Same skeleton registries as Observer/access_gate.
"""
import pytest

from core.gateway import ModelPolicy, SecretRef

TWIN_PAIRS = [
    ("l1", "I1"), ("O0", "00"), ("ace", "асе"), ("e1", "е1"),
    ("Ox", "Ох"), ("log1", "logl"), ("data_o", "data_0"),
    ("B1", "В1"), ("H1", "Η1"), ("M1", "Μ1"), ("gpt-5", "GPT-5"),
]


@pytest.mark.parametrize("a,b", TWIN_PAIRS)
def test_allow_visual_twins_refused(a, b):
    with pytest.raises(ValueError):
        ModelPolicy(allow=(a, b))


@pytest.mark.parametrize("hosts", [
    ("l1.example.com", "i1.example.com"),
    ("o0.example.com", "00.example.com"),
    ("log1.example.com", "logl.example.com"),
])
def test_host_visual_twins_refused(hosts):
    with pytest.raises(ValueError):
        SecretRef("key", hosts)


def test_cooldown_binds_visual_twin_spelling():
    policy = ModelPolicy(allow=("ace",))
    policy.cooldown("асе", 3600, now=1000)
    assert policy.choose("ace", now=1001) is None


def test_mutated_allow_twins_fail_closed_in_choose():
    policy = ModelPolicy(allow=("ace", "other"))
    policy.allow = ("ace", "асе")
    assert policy.choose("ace", now=1001) is None


def test_singleton_and_distinct_stay_valid():
    assert ModelPolicy(allow=("l1",)).choose("l1", now=1) == "l1"
    assert ModelPolicy(allow=("s5", "55")).allow == ("s5", "55")
    assert SecretRef("k", ("l1.example.com",)).allows("l1.example.com")
    assert not SecretRef("k", ("l1.example.com",)).allows("i1.example.com")
