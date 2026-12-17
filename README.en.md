# 🏔️ Fractal Highlander

[Русский](README.ru.md) · [Bilingual entry](README.md)

Fractal Highlander is a **sandbox research project** for a reliable partner around already trained LLMs. It is not production software and does not claim consciousness, semantic truth, or production authorization.

## Foundation

The foundation is **memory, essence, provenance, verifier, Observer, and permission boundaries** — contracts, not a database. All storage backends are **optional and replaceable, chosen per deployment**: LadybugDB (lightweight local graph, current lab path with SQLite), SQLite (single-file registry and receipts), PostgreSQL with pgvector (a worthy adult-deployment option: transactions, multi-user, facts and embeddings in one database), Neo4j (optional external graph, Cypher), Graphiti (optional episodic graph memory), and KuzuDB (optional for whoever wants it, honestly marked **archived**: no support is promised; LadybugDB is its living successor in the lab). Neo4j and Graphiti are **options, not the main path and not blockers**. Embeddings and the NLI semantic verifier are likewise replaceable components; the NLI verifier is not in runtime yet, so paraphrase honestly returns `UNKNOWN`. The current runtime still contains inherited Graphiti/Neo4j paths; the lab path uses LadybugDB + SQLite.

The LLM is a replaceable voice speaking through the system, not an authority by itself. Retrieval is not evidence, frequency is not authority, and derived memory is not proof.

## Current code state (2026-12-17)

- `core/` — 60 Python files including `__init__.py`: verifier, Observer, provenance, access gates, erasure, memory lifecycle, model policy, Agent v6, stage log, and point contracts.
- `core/verifier.py` — deterministic quote/answer verification. Without an NLI checker, paraphrase/entity substitution fails closed as `UNKNOWN` instead of false `CONFIRMED`. An NLI hook exists, but no semantic NLI verifier is wired into runtime.
- `core/observer.py` — Observer planning/context. `core/observer_stage_log.py` — append-only hash-chained reasoning stage log; sandbox contour, not wired into Agent v6 runtime.
- `core/crystal_titan_mentaury_contracts.py` — point contracts: Crystal span+hash provenance, Titan planner budget/VoI, Mentaury EPR active doubt. Tested in sandbox; not wired into runtime.
- `tests/` — 1084 `test_*.py` files; `tests/contract_suite.txt` lists 1067 contract files.
- Test collection on 2026-12-17: **43,734 tests collected**.
- Lab check on 2026-12-17: **311 passed** (`make test-lab`, LadybugDB + SQLite).
- Focused check: suite guard + Crystal/Titan/Mentaury contracts + Observer stage log — **27 passed**.
- Last full contract run before this snapshot (2026-12-17): **42,450 passed / 1 failed**; a full green run is **not** claimed for this snapshot.

## Honest limits

- No semantic verifier/NLI in runtime yet; the deterministic verifier abstains where meaning cannot be proved.
- Observer stage log and Crystal/Titan/Mentaury contracts are sandbox contours, not runtime paths.
- Same-script homoglyph skeletons and heuristic caps remain judgement areas.
- Large experiment corpora, PDFs, model-answer dumps, checkpoints, caches, virtual environments, and binary artifacts are not part of the code snapshot; experiment designs/reports that are small text files are included where listed.

## Run tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-lab.txt
make test-lab PYTHON=.venv/bin/python
make test-contracts PYTHON=.venv/bin/python
make test-collect PYTHON=.venv/bin/python
```

## Documentation map

- [System overview](SYSTEM_OVERVIEW.md)
- [AI/agent entrypoint](docs/ai/README.md)
- [Project journal](docs/PROJECT_JOURNAL.md)
- [Observer stage log](docs/OBSERVER_STAGE_LOG_QWEN_2026-12-16.md)
- [DeepSeek/Luna cross-check report](experiments/deepseek-luna-crosscheck-2026-12-16/REPORT.md)
- [Environment-vs-bare design](experiments/environment-vs-bare-scaling-2026-12-16/DESIGN.md)

The fixed project logo is unchanged.
