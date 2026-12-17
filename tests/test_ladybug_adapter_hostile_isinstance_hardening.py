"""Hostile ``__class__`` must not leak or spoof through the Ladybug adapter.

Classification is by real type (``issubclass(type(x), ...)``): a raising
``__class__`` property previously escaped verbatim (secret included) from
every raw ``isinstance`` site, a ``__class__=str/dict`` spoof crashed base
reads with raw TypeError, and a ``__class__=bool`` spoof was accepted as
``disposable`` -- attesting a mode nobody granted. Honest subclasses still
pass and are read via the base class. ``safe_type_name`` (lab base) is the
sanitiser on these error paths, so it is pinned here too.
"""

import pytest

from fractal_lab.backends import ladybug_adapter as la
from fractal_lab.backends.base import safe_type_name

SECRET = "SECRET-LEAK-0830"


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


_EXC = [RuntimeError, KeyboardInterrupt, SystemExit, _Boom]


@pytest.mark.parametrize("exc", _EXC)
def test_hostile_class_never_leaks(exc):
    calls = [
        lambda: la.clean_person_name(_hostile(exc)),
        lambda: la._lookup_person_name(_hostile(exc)),
        lambda: la._clean_age(_hostile(exc)),
        lambda: la.LadybugAdapter("x.db", disposable=_hostile(exc)),
        lambda: la.LadybugAdapter(_hostile(exc)),
        lambda: la.LadybugAdapter._validate_query(_hostile(exc), None),
        lambda: la.LadybugAdapter._validate_query("MATCH (n) RETURN n", _hostile(exc)),
        lambda: la.LadybugAdapter._validate_query(
            "MATCH (n) RETURN n", {_hostile(exc): 1}),
    ]
    for call in calls:
        with pytest.raises(ValueError) as caught:
            call()
        assert SECRET not in str(caught.value)
    assert la._is_catalog_already_exists(_hostile(exc)) is False
    assert la._is_missing_table(_hostile(exc)) is False
    assert safe_type_name(_hostile(exc)) in ("object", "H")
    # Opaque parameter values are data: passed through, never classified.
    query, params = la.LadybugAdapter._validate_query(
        "MATCH (n) RETURN n", {"k": _hostile(exc)})
    assert query == "MATCH (n) RETURN n" and "k" in params


@pytest.mark.parametrize("cls,call", [
    (str, lambda v: la.clean_person_name(v)),
    (str, lambda v: la._lookup_person_name(v)),
    (bool, lambda v: la.LadybugAdapter("x.db", disposable=v)),
    (str, lambda v: la.LadybugAdapter(v)),
    (str, lambda v: la.LadybugAdapter._validate_query(v, None)),
    (dict, lambda v: la.LadybugAdapter._validate_query("MATCH (n) RETURN n", v)),
    (str, lambda v: la.LadybugAdapter._validate_query("MATCH (n) RETURN n", {v: 1})),
])
def test_class_spoof_attests_nothing(cls, call):
    with pytest.raises(ValueError):
        call(_spoof(cls))
    assert la._is_catalog_already_exists(_spoof(RuntimeError)) is False


def test_honest_subclasses_still_pass():
    class MyStr(str):
        pass

    assert la.clean_person_name(MyStr(" Ada ")) == "Ada"
    assert la._clean_age(36) == 36
    assert safe_type_name(123) == "int"
    assert la._is_catalog_already_exists(
        RuntimeError("table already exists")) is True
    query, params = la.LadybugAdapter._validate_query(
        MyStr("MATCH (n) RETURN n"), {MyStr("k"): MyStr("v")})
    assert (query, params) == ("MATCH (n) RETURN n", {"k": "v"})
    adapter = la.LadybugAdapter(MyStr("x.db"), disposable=True)
    assert adapter.disposable is True
