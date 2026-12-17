"""Guards for scripts/ mutation surface (2026-12-15).

Legacy raw-driver mutators stay disabled; the embedding backfill must never
send erased/quarantined content to the external embedder or re-embed it;
diagnose must write only into an isolated group and never print secrets.
"""
import importlib.util
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def _src(name: str) -> str:
    return (SCRIPTS / name).read_text(encoding="utf-8")


def test_legacy_mutators_disabled_before_any_import():
    for name in ("cleanup_test_data.py", "migration_normalize_names.py",
                 "seed_identity.py", "cleanup_bad_nodes.py",
                 "migration_link_entities.py", "ingest_manifest.py",
                 "backfill_authored_edges.py"):
        first = _src(name).lstrip().splitlines()[0]
        assert first.startswith("raise SystemExit("), name
        assert "disabled" in first, name


def test_disabled_scripts_exit_without_touching_graph():
    for name in ("cleanup_test_data.py", "migration_normalize_names.py",
                 "seed_identity.py"):
        proc = subprocess.run([sys.executable, str(SCRIPTS / name)],
                              capture_output=True, text=True, timeout=30)
        assert proc.returncode != 0, name
        assert "disabled" in (proc.stderr + proc.stdout), name


def test_backfill_never_embeds_invisible_episodes():
    src = _src("backfill_episode_embeddings.py")
    assert 'visible_node("e")' in src
    # both the SELECT and the conditional SET are visibility-guarded
    assert src.count('visible_node("e")') >= 3  # select + update + stats
    assert "e.embedding IS NULL AND" in src.split("SET e.embedding")[0][-400:]
    assert "ORDER BY e.uuid" in src
    assert "MAX_BATCHES" in src


def test_backfill_vector_validation():
    spec = importlib.util.spec_from_file_location(
        "bf", SCRIPTS / "backfill_episode_embeddings.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._valid_vec([0.1] * 1536)
    assert not mod._valid_vec([float("nan")] * 1536)
    assert not mod._valid_vec([float("inf")] * 1536)
    assert not mod._valid_vec([True] * 1536)
    assert not mod._valid_vec((0.1,) * 1536)
    assert not mod._valid_vec([0.1] * 10)
    assert not mod._valid_vec(None)


def test_diagnose_isolated_group_and_no_secret_prints():
    src = _src("diagnose.py")
    assert "diagnostic-" in src and "group_id=diag_group" in src
    assert "group_id: $gid" in src  # scoped delete
    assert "import traceback" not in src and "traceback." not in src  # comments may name it
    assert "{uri}" not in src
