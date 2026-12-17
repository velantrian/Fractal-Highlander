import pytest
from core.provenance_persistence import _label, _normalized_metadata

SECRET = "SECRET_XYZ"

class _Custom(BaseException):
    pass

def _hostile(exc):
    class H:
        @property
        def __class__(self):
            raise exc(SECRET)
    return H()

class _Spoof:
    @property
    def __class__(self):
        return str

_PATHS = [
    lambda h: _label(h, "provenance_agent"),
    lambda h: _normalized_metadata({"provenance_agent": h}),
    lambda h: _normalized_metadata({"payload_sha256": h}),
    lambda h: _normalized_metadata({"derived_source_ids": [h]}),
]

@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit, _Custom, RuntimeError])
@pytest.mark.parametrize("path", _PATHS)
def test_hostile_class_does_not_escape(exc, path):
    with pytest.raises((TypeError, ValueError)) as caught:
        path(_hostile(exc))
    assert SECRET not in str(caught.value)

@pytest.mark.parametrize("path", _PATHS)
def test_spoofed_class_refused(path):
    with pytest.raises((TypeError, ValueError)):
        path(_Spoof())

def test_controls_still_pass():
    assert _label("agent-1", "provenance_agent") == "agent-1"
    class Sub(str):
        pass
    assert _label(Sub("agent-2"), "provenance_agent") == "agent-2"
    out = _normalized_metadata({"payload_sha256": "A" * 64, "derived_source_ids": ["src-1"]})
    assert out["payload_sha256"] == "a" * 64
    assert out["derived_source_ids"] == ["src-1"]
