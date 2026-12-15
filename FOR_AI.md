# 🤖🏔️ FOR AI — Fractal Highlander: upload this project to the repository

> **For the AI agent who receives this package from Велан (Velan).**
> **Для ИИ-агента, который получит этот пакет от Велана.**

## 🎯 Your task / Твоя задача

Upload the complete Fractal Highlander project from the archive in this Drive folder to the public GitHub repository:

**https://github.com/velantrian/Fractal-Highlander**

The repository already exists, is public, and currently contains only an initial commit with an empty README. Muse prepared the full snapshot but could not push it because the new repository was not selected in the Muse GitHub App installation (push returned 403). Велан will give this package to another AI to complete the upload.

Загрузи весь проект Fractal Highlander из архива в этой папке Drive в публичный репозиторий выше. Репозиторий уже создан и публичен, там пока только initial commit с пустым README. Muse подготовила снимок, но push вернул 403, потому что новый репозиторий не был выбран в установке Muse GitHub App. Велан передаст пакет другому ИИ, чтобы завершить загрузку.

## 📖 Read in this order / Порядок чтения

After unpacking the archive, read exactly in this order:

1. `START_HERE.md` — entry point for humans and AI.
2. `README.md` — bilingual EN/RU project face: Caucasus highlander landscape, architecture, status, quick start.
3. `docs/AI-AGENTS.md` — rules for AI agents: reading order, provenance, honest unknown.
4. `docs/README.md` — documentation map / «карта селения».
5. `docs/ARCHITECTURE.md` — architecture.
6. `docs/OBSERVER.md` — experimental Observer essence planner and the unsolved problem.

## 📦 Archive structure / Структура архива

- 440 files, UTF-8 snapshot of the sandbox project as of 2026-12-15.
- Code: `core/`, `queries/`, `layers/`, `api/`, `mcp_server/`, `experience/`, `knowledge/`, `eval/`, `benchmarks/`, `migrations/`.
- Tests: `tests/` with `tests/contract_suite.txt`.
- Docs: `README.md`, `START_HERE.md`, `docs/` (bilingual EN/RU).
- Art: `assets/highlander-landscape.svg` — original Caucasus highlander landscape (mountains, stone village and watchtower, tree, spring, highlander warrior, craftsman, children). It is already referenced from README, START_HERE and docs.
- Excluded on purpose: `.env`, keys/tokens, venv, caches, experiments, large raw corpora/results. Secret scan was clean; the only PRIVATE KEY match anywhere was a synthetic redaction test.
- The fixed Highlander logo `logo.webp` is binary and is not inside this UTF-8 snapshot. Do not regenerate or change the logo; Велан fixed it. If you can upload binaries, ask Велан for the logo file or leave the SVG landscape as the repo hero.

## 🧪 Test state at packaging / Состояние тестов

- Contract suite: **1949 passed, twice**.
- Lab (LadybugDB + SQLite): **55 passed**.
- Observer experimental line included: `core/observer.py` (EssenceState + Planner), +7 tests initially, later hardened.
- Neo4j is **not** required. LadybugDB is the main graph, SQLite the honest registry. Do not treat skipped Neo4j tests as a blocker.

## 👁️ Observer: the unsolved problem / Нерешённая проблема

Велан's idea: however powerful an LLM is, it cannot hold everything in mind and match it correctly; it immediately looks at everything. Inside the weights there is no observation module that holds the overall essence and then knows where to look.

Highlander implements an external prototype: EssenceState (gist, goal, map/index, open questions, contradictions, provenance, owner/scope, version) + Planner that chooses subgraph / memory / documents / graph operator under a context budget and honestly returns **unknown** when the index has nowhere to look.

Evidence so far is synthetic only: 500 distractors, target found 2/2, Observer context 66–76 chars vs 95,065 baseline, 0 false confirmations.

Nemotron 3.5 Super audit (one reasoning-high call, 2026-12-15) verdict: the problem is real as context engineering, but Observer is so far an **unproven RAG-planner**, not a solution. Risks: gist drift, smoothing contradictions, retrieve noise, uncalibrated unknown. Proof requires head-to-head on a real corpus against vector RAG, GraphRAG, MemGPT paging and long-context LLM, ablation of EssenceState/Planner, contradiction tests and unknown calibration. If two iterations bring no significant gain, close the line.

Do not claim Observer is proven. Do not claim consciousness. This is a research sandbox, not production.

## ⚖️ Rules / Правила

- **Provenance before assertion:** every claim needs a source; verified ≠ self-attested; repeats are not evidence.
- **Honest unknown:** if evidence is missing, say unknown; never invent.
- **Idea ≠ implementation ≠ evidence ≠ authorization.**
- Do not publish secrets. Do not add `.env`, keys or tokens to the repository.
- Do not change the fixed Highlander logo.
- Keep README and docs bilingual EN/RU and keep the highlander landscape оформление.
- Sandbox, not production. No production or consciousness claims.

## ✅ After push, verify / После push проверь

1. Repository root shows the bilingual README with the landscape SVG rendering.
2. `START_HERE.md` and `docs/AI-AGENTS.md` links work; no broken relative links.
3. File count matches the archive (440 files plus this FOR AI note if you include it).
4. Report back to Велан: repository link, commit link, file count, and anything you could not upload (for example the binary logo).

🌿 Thank you. Work carefully, check at the root, and keep the spring clean: evidence first.
