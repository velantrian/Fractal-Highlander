"""Registry guard for raw driver queries outside the contract layer.

Audit 2026-12-16 (Gemini-curator task): every raw ``execute_query`` /
``driver.session()`` / ``session.run()`` call in the legacy/script scope
(``scripts/`` incl. ``legacy/`` and ``manual/``, ``benchmarks/``,
``eval/``, ``visualization/``, ``migrations/``) is listed below with its
risk class.  A new raw site, a removed one, or a site whose bound
mechanism disappears fails this test loudly instead of slipping in
silently -- the state the red probe found (20 sites, no registry).

Risk classes (2026-12-16 census, 20 call sites):
- ``bounded_direct`` (10): the call itself is the argument of
  ``core.driver_bounds.bounded_await``, or is assigned to a name whose
  next and only read is that argument; values travel as ``$params``
  or the statement is a constant / validated read-only file statement.
- ``bounded_enclosing`` (5): the call sits in a closure (``_call`` /
  ``_probe``) that the enclosing function passes to ``bounded_await``.
- ``server_timeout_read`` (2): sync diagnostics; session is
  ``READ_ACCESS`` and ``session.run`` carries ``Query(timeout=30s)``.
- ``sync_disposable_constant`` (3): ``scripts/test_neo4j.py seed_decoy``
  -- sync, unbounded client-side, but constant statements only, against
  a disposable marker-verified test container; ``db.awaitIndexes(120)``
  is server-bounded.  OPEN/plan: give the sync driver explicit
  connection/transaction timeouts when that script is next touched;
  until then this registry pins the count so it cannot grow quietly.

Injection census: 0 f-string / ``%`` / ``.format`` Cypher in scope;
every ``+`` concatenation touching a Cypher literal adds only
``visible_node(...)`` / ``visible_edge(...)`` fragments (erasure
visibility predicates with constant variable names).  Dead code:
``scripts/legacy/new_features_pre_refactor.py`` holds 4 mock
``execute_query`` attribute references, unreachable behind its
import-time ``ImportError`` guard -- pinned below.
``benchmarks/``, ``eval/`` and ``migrations/`` have 0 raw sites.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCOPE_ROOTS = ("scripts", "benchmarks", "eval", "visualization", "migrations")
RAW_ATTRS = ("execute_query", "execute_write", "execute_read", "session")
CYPHER_START = re.compile(
    r"^\s*(MATCH|OPTIONAL|CREATE|MERGE|DELETE|DETACH|RETURN|CALL|"
    r"UNWIND|WITH|SHOW|SET|REMOVE|DROP)\b", re.IGNORECASE)
CYPHER_ANY = re.compile(
    r"\b(MATCH|CREATE|MERGE|DELETE|DETACH|RETURN|UNWIND|SHOW)\b")
FRAGMENT_BUILDERS = ("visible_node", "visible_edge")

# (path, qualname, attr, occurrence) -> risk class.  Line numbers are
# deliberately not part of the key: they drift; the failure message
# prints the current file:line for every unregistered/missing site.
REGISTRY = {
    ("scripts/_diagnostics.py", "read_session", "session", 0):
        "server_timeout_read",
    ("scripts/_diagnostics.py", "run_read_query", "run", 0):
        "server_timeout_read",
    ("scripts/analyze_graph.py", "_query", "execute_query", 0):
        "bounded_direct",
    ("scripts/audit_authorship.py", "_query", "execute_query", 0):
        "bounded_direct",
    ("scripts/audit_group_ids.py", "main", "execute_query", 0):
        "bounded_direct",
    ("scripts/backfill_episode_embeddings.py", "backfill_embeddings",
     "execute_query", 0): "bounded_direct",
    ("scripts/backfill_episode_embeddings.py", "backfill_embeddings",
     "execute_query", 1): "bounded_direct",
    ("scripts/backfill_episode_embeddings.py", "backfill_embeddings",
     "execute_query", 2): "bounded_direct",
    ("scripts/debug_memory_test.py", "_query", "execute_query", 0):
        "bounded_direct",
    ("scripts/diagnose.py", "check_neo4j._probe", "session", 0):
        "bounded_enclosing",
    ("scripts/diagnose.py", "check_neo4j._probe", "run", 0):
        "bounded_enclosing",
    ("scripts/diagnose.py", "check_graphiti", "execute_query", 0):
        "bounded_direct",
    ("scripts/erasure_dry_run.py", "ReadOnlyGraph.execute_query",
     "execute_query", 0): "bounded_direct",
    ("scripts/manual/linking_live.py", "test_live_linking",
     "execute_query", 0): "bounded_direct",
    ("scripts/test_neo4j.py", "seed_decoy", "execute_query", 0):
        "sync_disposable_constant",
    ("scripts/test_neo4j.py", "seed_decoy", "execute_query", 1):
        "sync_disposable_constant",
    ("scripts/test_neo4j.py", "seed_decoy", "execute_query", 2):
        "sync_disposable_constant",
    ("visualization/visualization_export.py", "_run_query._call",
     "execute_query", 0): "bounded_enclosing",
    ("visualization/visualization_export.py", "_run_query._call",
     "session", 0): "bounded_enclosing",
    ("visualization/visualization_export.py", "_run_query._call",
     "run", 0): "bounded_enclosing",
}

DEAD_MOCK_REFS = {"scripts/legacy/new_features_pre_refactor.py": 4}


def _scan(root: Path, scope_roots=SCOPE_ROOTS):
    """All raw driver call sites under scope, with bound evidence."""
    sites = []
    for scope in scope_roots:
        base = root / scope
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            src = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
            parents = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            counters = {}

            def qualname(node):
                parts = []
                while node in parents:
                    node = parents[node]
                    if isinstance(node, (ast.FunctionDef,
                                         ast.AsyncFunctionDef,
                                         ast.ClassDef)):
                        parts.append(node.name)
                return ".".join(reversed(parts)) or "<module>"

            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)):
                    continue
                attr = node.func.attr
                recv = ast.get_source_segment(src, node.func.value) or ""
                if attr not in RAW_ATTRS and not (
                        attr == "run" and "session" in recv):
                    continue
                qual = qualname(node)
                key3 = (rel, qual, attr)
                occ = counters.get(key3, 0)
                counters[key3] = occ + 1
                # bounded_await ancestor (direct) ?
                bounded_direct = False
                anc = node
                while anc in parents:
                    anc = parents[anc]
                    if isinstance(anc, ast.Call) and (
                            getattr(anc.func, "id", None) == "bounded_await"
                            or getattr(anc.func, "attr", None)
                            == "bounded_await"):
                        bounded_direct = True
                        break
                # Same call split in two: ``pending = x.execute_query()``
                # (so a synchronous raise is caught on its own), then
                # ``bounded_await(pending, ...)``. Only when that is the
                # very next mention of the name and its only read before
                # any reassignment: anything else could await or leak
                # the raw call unbounded.
                assign = parents.get(node)
                if (not bounded_direct and isinstance(assign, ast.Assign)
                        and len(assign.targets) == 1
                        and isinstance(assign.targets[0], ast.Name)):
                    func = assign
                    while func in parents and not isinstance(
                            func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        func = parents[func]
                    target = assign.targets[0]
                    later = sorted(
                        (n for n in ast.walk(func)
                         if isinstance(n, ast.Name) and n.id == target.id
                         and (n.lineno, n.col_offset)
                         > (target.lineno, target.col_offset)),
                        key=lambda n: (n.lineno, n.col_offset))
                    call = parents.get(later[0]) if later else None
                    bounded_direct = (
                        isinstance(call, ast.Call)
                        and getattr(call.func, "id", None) == "bounded_await"
                        and call.args[:1] == later[:1]
                        and (len(later) == 1
                             or isinstance(later[1].ctx, ast.Store)))
                # enclosing closure passed to bounded_await by name?
                bounded_enclosing = False
                if "." in qual:
                    inner = qual.rsplit(".", 1)[1]
                    for cand in ast.walk(tree):
                        if (isinstance(cand, ast.Call)
                                and getattr(cand.func, "id", None)
                                == "bounded_await"
                                and cand.args
                                and isinstance(cand.args[0], ast.Call)
                                and getattr(cand.args[0].func, "id", None)
                                == inner):
                            bounded_enclosing = True
                arg = node.args[0] if node.args else None
                sites.append({
                    "key": (rel, qual, attr, occ),
                    "where": f"{rel}:{node.lineno}",
                    "bounded_direct": bounded_direct,
                    "bounded_enclosing": bounded_enclosing,
                    "arg_is_constant": isinstance(arg, ast.Constant)
                    and isinstance(arg.value, str),
                    "src": src,
                })
    return sites


def _injection_findings(root: Path, scope_roots=SCOPE_ROOTS):
    """Interpolated Cypher: f-string / % / .format / unsafe '+'."""
    findings = []
    for scope in scope_roots:
        base = root / scope
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            src = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.JoinedStr):
                    consts = [v.value for v in node.values
                              if isinstance(v, ast.Constant)]
                    if consts and CYPHER_START.search(consts[0]):
                        findings.append(
                            f"{rel}:{node.lineno} f-string Cypher")
                elif isinstance(node, ast.BinOp) and isinstance(
                        node.op, ast.Mod):
                    left = node.left
                    if (isinstance(left, ast.Constant)
                            and isinstance(left.value, str)
                            and CYPHER_ANY.search(left.value)):
                        findings.append(
                            f"{rel}:{node.lineno} %-formatted Cypher")
                elif isinstance(node, ast.Call) and isinstance(
                        node.func, ast.Attribute) \
                        and node.func.attr == "format":
                    recv = node.func.value
                    if (isinstance(recv, ast.Constant)
                            and isinstance(recv.value, str)
                            and CYPHER_ANY.search(recv.value)):
                        findings.append(
                            f"{rel}:{node.lineno} .format Cypher")
                elif isinstance(node, ast.Call) and getattr(
                        node.func, "id", None) == "getattr" \
                        and len(node.args) >= 2 \
                        and isinstance(node.args[1], ast.Constant) \
                        and node.args[1].value in RAW_ATTRS + ("run",):
                    findings.append(
                        f"{rel}:{node.lineno} getattr raw-driver evasion")
            # '+' concatenation: only outermost Add nodes, and every
            # non-constant operand must be a visibility-fragment call.
            parents = {}
            for node in ast.walk(tree):
                for child in ast.iter_child_nodes(node):
                    parents[child] = node
            for node in ast.walk(tree):
                if not (isinstance(node, ast.BinOp)
                        and isinstance(node.op, ast.Add)):
                    continue
                parent = parents.get(node)
                if isinstance(parent, ast.BinOp) and isinstance(
                        parent.op, ast.Add):
                    continue
                operands = []

                def flatten(n):
                    if isinstance(n, ast.BinOp) and isinstance(
                            n.op, ast.Add):
                        flatten(n.left)
                        flatten(n.right)
                    else:
                        operands.append(n)

                flatten(node)
                consts = [o.value for o in operands
                          if isinstance(o, ast.Constant)
                          and isinstance(o.value, str)]
                if not any(CYPHER_ANY.search(c) for c in consts):
                    continue
                for operand in operands:
                    if isinstance(operand, ast.Constant):
                        continue
                    if (isinstance(operand, ast.Call)
                            and getattr(operand.func, "id", None)
                            in FRAGMENT_BUILDERS
                            and all(isinstance(a, ast.Constant)
                                    for a in operand.args)):
                        continue
                    findings.append(
                        f"{rel}:{node.lineno} Cypher '+' with "
                        f"non-fragment operand: "
                        f"{ast.get_source_segment(src, operand)!r}")
    return findings


def test_raw_driver_sites_match_registry_exactly():
    sites = _scan(ROOT)
    found = {s["key"]: s for s in sites}
    new = [found[k]["where"] + f" {k[1]}.{k[2]}"
           for k in sorted(found) if k not in REGISTRY]
    missing = [str(k) for k in sorted(REGISTRY) if k not in found]
    assert not new, (
        "new raw execute_query/session site(s) outside the contract "
        "layer -- bound it (bounded_await / server timeout), parametrise "
        f"values as $params, then register it here: {new}")
    assert not missing, (
        f"registered raw site(s) gone -- update the registry: {missing}")
    assert len(sites) == len(REGISTRY) == 20


def test_each_registered_site_keeps_its_bound_mechanism():
    for site in _scan(ROOT):
        risk = REGISTRY[site["key"]]
        where = site["where"]
        if risk == "bounded_direct":
            assert site["bounded_direct"], (
                f"{where}: no longer inside bounded_await")
        elif risk == "bounded_enclosing":
            assert site["bounded_enclosing"], (
                f"{where}: enclosing closure no longer passed to "
                "bounded_await")
        elif risk == "server_timeout_read":
            assert "READ_ACCESS" in site["src"], where
            assert "Query(cypher, timeout=" in site["src"], where
        elif risk == "sync_disposable_constant":
            assert site["arg_is_constant"], (
                f"{where}: disposable-seed statement must stay a "
                "constant (no interpolation into a sync raw query)")
            assert "disposable" in site["src"].lower(), where
        else:  # registry typo must not silently pass
            raise AssertionError(f"{where}: unknown risk class {risk!r}")


def test_no_interpolated_cypher_or_getattr_evasion_in_scope():
    assert _injection_findings(ROOT) == []


def test_dead_legacy_mock_refs_stay_unreachable_and_pinned():
    for rel, expected in DEAD_MOCK_REFS.items():
        src = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
        refs = [n.lineno for n in ast.walk(tree)
                if isinstance(n, ast.Attribute)
                and n.attr == "execute_query"]
        assert len(refs) == expected, (rel, refs)
        guard = src.index("raise ImportError")
        guard_line = src[:guard].count("\n") + 1
        assert guard_line < min(refs), (
            f"{rel}: mock refs must stay below the import guard")


def test_scanner_catches_a_new_raw_site(tmp_path):
    pkg = tmp_path / "scripts"
    pkg.mkdir()
    (pkg / "new_legacy.py").write_text(
        "async def go(driver, name):\n"
        "    return await driver.execute_query(\n"
        "        f\"MATCH (n {{name: '{name}'}}) RETURN n\")\n"
        "    x = getattr(driver, 'execute_query')\n",
        encoding="utf-8")
    sites = _scan(tmp_path)
    assert [s["key"] for s in sites] == [
        ("scripts/new_legacy.py", "go", "execute_query", 0)]
    assert sites[0]["key"] not in REGISTRY
    assert not sites[0]["bounded_direct"]
    findings = _injection_findings(tmp_path)
    assert any("f-string Cypher" in f for f in findings), findings
    assert any("getattr" in f for f in findings), findings


def test_scanner_accepts_bounded_parametrised_site(tmp_path):
    pkg = tmp_path / "scripts"
    pkg.mkdir()
    (pkg / "ok.py").write_text(
        "async def go(driver, name):\n"
        "    return await bounded_await(driver.execute_query(\n"
        "        'MATCH (n {name: $name}) RETURN n', name=name), 30.0)\n",
        encoding="utf-8")
    sites = _scan(tmp_path)
    assert len(sites) == 1 and sites[0]["bounded_direct"]
    assert _injection_findings(tmp_path) == []


def _split_site(tmp_path, *body):
    pkg = tmp_path / "scripts"
    pkg.mkdir()
    (pkg / "split.py").write_text(
        "async def go(driver):\n"
        "    try:\n"
        "        pending = driver.execute_query('MATCH (n) RETURN n')\n"
        "    except BaseException:\n"
        "        raise RuntimeError('not started') from None\n"
        + "".join(f"    {line}\n" for line in body), encoding="utf-8")
    sites = _scan(tmp_path)
    assert len(sites) == 1
    return sites[0]["bounded_direct"]


def test_scanner_accepts_a_call_started_then_bounded(tmp_path):
    assert _split_site(tmp_path, "return await bounded_await(pending, 30.0)")


@pytest.mark.parametrize("body", [
    ("return await pending",),
    ("await pending", "return await bounded_await(pending, 30.0)"),
    ("return await bounded_await(other(), pending)",),
    ("await bounded_await(pending, 30.0)", "return await pending"),
    ("return pending",),
    ("pending = driver.other()", "return await bounded_await(pending, 30.0)"),
])
def test_scanner_refuses_a_started_call_left_unbounded(tmp_path, body):
    assert not _split_site(tmp_path, *body)
