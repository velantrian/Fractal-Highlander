"""Scripts/benchmarks Mc-virama twins + currency phantoms.

The scripts/ and benchmarks/ surfaces kept the pre-wave table: the nine
Mc viramas / musical stems were absent from their invisible sets, so
«personal»+virama minted twin report lines, module paths, manifest
entries, backfill uuid/groups, benchmark run_ids, env credentials and
API hosts rendering as the honest spelling, «DEL»+virama+«ETE» split a
forbidden word past the audit check, and a bare «$»/«€»/«+» (every S
category counted as a visible base) attested phantom identities.
Prose stays prose: «...»/«$» as a docstring, manifest description or
diagnostic line is still visible text.
"""
import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


diag = _load("scripts/_diagnostics.py", "diag_mc_virama")
gpm = _load("scripts/generate_project_map.py", "gpm_mc_virama")
j2m = _load("scripts/json_to_markdown_manifest.py", "j2m_mc_virama")
bf = _load("scripts/backfill_episode_embeddings.py", "bf_mc_virama")
bm = _load("benchmarks/benchmark.py", "bm_mc_virama")
ag = _load("scripts/audit_group_ids.py", "ag_mc_virama")
bk = _load("scripts/backup_manifest.py", "bk_mc_virama")
ed = _load("scripts/erasure_dry_run.py", "ed_mc_virama")
dg = _load("scripts/diagnose.py", "dg_mc_virama")
ac = _load("scripts/_api_client.py", "ac_mc_virama")

VIRAMAS = ("\ua953\ua9c0\U000111c0\U00011235\U0001134d\U000116b6"
           "\U0001193d\U0001d165\U0001d16d")
PHANTOMS = ["$", "€", "£", "+", "^", "~", "...", "___"]
HONEST = ["Велан", "café", "$100", "☀", "का", "42", "u-1"]


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_diagnostics_inert_and_env_virama_twin_refused(v):
    assert diag.inert("personal" + v) == "personal"
    assert diag.clean_env_value("neo4j" + v) is None
    assert dg._clean_env("sk-abc" + v) is None


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_env_phantom_refused_but_prose_kept(phantom):
    assert diag.clean_env_value(phantom) is None
    assert dg._clean_env(phantom) is None
    assert diag.inert(phantom) == phantom  # a diagnostic line is prose


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_project_map_virama_twin_refused(v):
    assert gpm._dirty_path_part("core" + v) is True
    assert v not in gpm._clean_doc("core" + v + " doc")


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_manifest_virama_twin_refused(v):
    assert v not in j2m._inert("core" + v)
    with pytest.raises(ValueError):
        j2m._required(v, "module", limit=100)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_manifest_required_phantom_refused_prose_kept(phantom):
    with pytest.raises(ValueError):
        j2m._required(phantom, "module", limit=100)
    assert j2m._inert(phantom).replace("\\", "") == phantom


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_backfill_id_virama_twin_refused(v):
    assert bf._clean_id("personal" + v) is None
    assert bf._clean_group("personal" + v) == (False, None)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_backfill_id_phantom_refused(phantom):
    assert bf._clean_id(phantom) is None


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_benchmark_run_id_virama_twin_refused(v):
    with pytest.raises(ValueError):
        bm._clean_run_id("run" + v)


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_benchmark_run_id_phantom_refused(phantom):
    with pytest.raises(ValueError):
        bm._clean_run_id(phantom)


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_audit_statement_virama_refused(v):
    with pytest.raises(ValueError, match="invisible"):
        ag._validate_read_only(
            f"MATCH (n) DEL{v}ETE n RETURN count(n) LIMIT 1")
    with pytest.raises(ValueError, match="invisible"):
        ag._validate_read_only(
            f"MATCH (n) RETURN count(n) LIMIT 1 // x{v}")


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_report_inert_virama_twin_blanked(v):
    assert v not in bk._inert("path" + v + " forged")
    assert v not in ed._inert("personal" + v)


@pytest.mark.parametrize("v", list(VIRAMAS))
def test_api_base_virama_host_twin_refused(v):
    with pytest.raises(RuntimeError):
        ac.validated_base(f"https://exam{v}ple.com")


@pytest.mark.parametrize("good", HONEST)
def test_honest_spellings_still_pass(good):
    assert bf._clean_id(good) == good
    assert bm._clean_run_id(good) == good
    assert j2m._required(good, "module", limit=100) == good
    assert diag.clean_env_value(good) == good
    assert gpm._dirty_path_part(good) is False


def test_honest_statement_and_base_still_pass():
    ag._validate_read_only("MATCH (n) RETURN count(n) LIMIT 1")
    assert ac.validated_base("http://127.0.0.1:8000") == \
        "http://127.0.0.1:8000"
    assert gpm._clean_doc("$") == "$"  # docstring prose stays prose
