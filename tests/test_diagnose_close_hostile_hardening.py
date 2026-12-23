"""diagnose_full/diagnose_schema hostile close hardening (2026-12-17).

Both scripts closed the driver with a raw ``driver.close()`` in
``finally``: a hostile close raising KeyboardInterrupt/SystemExit/
custom BaseException/RuntimeError with a secret-bearing message
replaced the finished report (probe 8/8 holes), bypassing the
scripts' own main guards. Cleanup now goes through
``_diagnostics.safe_close`` (graph_health mirror); the report stands.
"""
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

SECRET = "SECRET_XYZ"


class Boom(BaseException):
    pass


class _Sess:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _load(name, exc):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.read_session = lambda d: _Sess()
    m.run_read_query = lambda s, q: [{"group_id": "g", "cnt": 1}]

    class Driver:
        def close(self):
            raise exc

    m.neo4j_driver_from_env = lambda: Driver()
    return m


@pytest.mark.parametrize("name,fn", [("diagnose_full", "run_full_diagnostics"),
                                     ("diagnose_schema", "run_diagnostics")])
@pytest.mark.parametrize("exc", [KeyboardInterrupt(SECRET), SystemExit(SECRET),
                                 Boom(SECRET), RuntimeError(SECRET)])
def test_hostile_close_keeps_report(name, fn, exc, capsys):
    m = _load(name, exc)
    getattr(m, fn)()  # must not raise
    assert SECRET not in capsys.readouterr().out


@pytest.mark.parametrize("name,fn", [("diagnose_full", "run_full_diagnostics"),
                                     ("diagnose_schema", "run_diagnostics")])
def test_honest_close_still_closes(name, fn):
    closed = []
    m = _load(name, RuntimeError("unused"))

    class Driver:
        def close(self):
            closed.append(True)

    m.neo4j_driver_from_env = lambda: Driver()
    getattr(m, fn)()
    assert closed == [True]
