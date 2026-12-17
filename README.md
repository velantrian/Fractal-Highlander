# 🏔️ Fractal Highlander

[English](README.en.md) · [Русский](README.ru.md)

---

[Русский](README.ru.md) · [Bilingual entry](README.md)

Fractal Highlander is a **sandbox research project** for a reliable partner around already trained LLMs. It is not production software and does not claim consciousness, semantic truth, or production authorization.

## Foundation

The foundation is **memory, essence, provenance, verifier, Observer, and permission boundaries** — contracts, not a database. All storage backends are **optional and replaceable, chosen per deployment**: LadybugDB (lightweight local graph, current lab path with SQLite), SQLite (single-file registry and receipts), PostgreSQL with pgvector (a worthy adult-deployment option: transactions, multi-user, facts and embeddings in one database), Neo4j (optional external graph, Cypher), Graphiti (optional episodic graph memory), and KuzuDB (optional for whoever wants it, honestly marked **archived**: no support is promised; LadybugDB is its living successor in the lab). Neo4j and Graphiti are **options, not the main path and not blockers**. Embeddings and the NLI semantic verifier are likewise replaceable components; the NLI verifier is not in runtime yet, so paraphrase honestly returns `UNKNOWN`. The current runtime still contains inherited Graphiti/Neo4j paths; the lab path uses LadybugDB + SQLite.

The LLM is a replaceable voice speaking through the system, not an authority by itself. Retrieval is not evidence, frequency is not authority, and derived memory is not proof.

## Current code state (2026-12-17)

- `core/` — 59 Python files including `__init__.py`: verifier, Observer, provenance, access gates, erasure, memory lifecycle, model policy, Agent v6, stage log, and point contracts.
- `core/verifier.py` — deterministic quote/answer verification. Without an NLI checker, paraphrase/entity substitution fails closed as `UNKNOWN` instead of false `CONFIRMED`. An NLI hook exists, but no semantic NLI verifier is wired into runtime.
- `core/observer.py` — Observer planning/context. `core/observer_stage_log.py` — append-only hash-chained reasoning stage log; sandbox contour, not wired into Agent v6 runtime.
- `core/crystal_titan_mentaury_contracts.py` — point contracts: Crystal span+hash provenance, Titan planner budget/VoI, Mentaury EPR active doubt. Tested in sandbox; not wired into runtime.
- `tests/` — 1084 `test_*.py` files at this snapshot moment; `tests/contract_suite.txt` lists 1067 contract files (counts move as parallel sandbox cycles add tests).
- Test collection on 2026-12-17: **43,734 tests collected**.
- Lab check on 2026-12-17: **311 passed** (`make test-lab`, LadybugDB + SQLite).
- Focused check: suite guard + Crystal/Titan/Mentaury contracts + Observer stage log — **27 passed**.
- Last full contract run before this snapshot (2026-12-17): **42,450 passed / 1 failed**; a full green run is **not** claimed for this snapshot.

## Honest limits

- No semantic verifier/NLI in runtime yet; the deterministic verifier abstains where meaning cannot be proved.
- Observer stage log and Crystal/Titan/Mentaury contracts are sandbox contours, not runtime paths.
- Same-script homoglyph skeletons and heuristic caps remain judgement areas.
- Large experiment corpora, PDFs, model-answer dumps, checkpoints, caches, virtual environments, and binary artifacts are not part of the code snapshot; experiment designs/reports that are small text files are included where listed.

## Persist outcome visibility

Every background write receives a `persist_id`; its `persist_status` is one of `pending`, `persisted`, `partial`, `unconfirmed`, `failed`, or `unknown`. `unknown` and `unconfirmed` are not success and not proof that data is absent. Long-document counters include `chunks`, `added`, `skipped_existing`, `skipped_claim_held`, `unconfirmed_existing`, `unconfirmed_writes`, `failed_chunks`, and `degraded_chunks`.

## MCP strict read-receipt mode

Compatibility default is `FRACTAL_MCP_REQUIRE_READ_RECEIPT=0`. With owner opt-in `FRACTAL_MCP_REQUIRE_READ_RECEIPT=1`, every `memory.remember` and `memory.upload` needs a valid read receipt, including standalone notes; older clients without receipts are refused. See [MCP usage](docs/MCP_USAGE.md).

## Bounded retrieval policy

Retrieval routing is GraphRAG-inspired, with modes `auto`, `local`, `global`, and `drift` over the same memory graph — not a second retrieval engine. Microsoft GraphRAG / KAG / CAG are research references, not parallel active pipelines. See [GRAPHRAG_RETRIEVAL.md](docs/GRAPHRAG_RETRIEVAL.md).

## Run tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-lab.txt
make test-lab PYTHON=.venv/bin/python
make test-contracts PYTHON=.venv/bin/python
make test-collect PYTHON=.venv/bin/python
```

## Documentation map

- [Installation and environment](docs/INSTALLATION.md) · [Установка и окружение](docs/INSTALLATION.ru.md)
- [System overview](SYSTEM_OVERVIEW.md)
- [AI/agent entrypoint](docs/ai/README.md)
- [Project journal](docs/PROJECT_JOURNAL.md)
- [Observer stage log](docs/OBSERVER_STAGE_LOG_QWEN_2026-12-16.md)
- [DeepSeek/Luna cross-check report](experiments/deepseek-luna-crosscheck-2026-12-16/REPORT.md)
- [Environment-vs-bare design](experiments/environment-vs-bare-scaling-2026-12-16/DESIGN.md)

The fixed project logo is unchanged.

---

[English](README.en.md) · [Двуязычный вход](README.md)

Fractal Highlander — **исследовательская песочница** надёжного партнёра вокруг уже обученных LLM. Это не production, не доказательство сознания, не семантическая истина и не разрешение на production.

## Основа

Основа — **память, суть, provenance, verifier, Observer и границы разрешений**, то есть контракты, а не база. Все хранилища **опциональны и сменны, выбираются под развёртывание**: LadybugDB (лёгкий локальный граф, нынешний lab-путь с SQLite), SQLite (однофайловый реестр и квитанции), PostgreSQL с pgvector (достойная опция взрослого развёртывания: транзакции, много пользователей, факты и эмбеддинги в одной базе), Neo4j (опциональный внешний граф, Cypher), Graphiti (опциональная эпизодическая граф-память) и KuzuDB (опционально тому, кто хочет, честно помечен **archived**: поддержка не обещается; LadybugDB — его живой наследник в лаборатории). Neo4j и Graphiti — **варианты на выбор, а не главный путь и не блокеры**. Embeddings и NLI semantic verifier тоже сменные компоненты; NLI в runtime пока нет, поэтому парафраз честно возвращает `UNKNOWN`. В текущем runtime ещё есть унаследованные пути Graphiti/Neo4j; lab-путь использует LadybugDB + SQLite.

LLM — заменяемый голос, говорящий через систему, а не авторитет сама по себе. Найденное в памяти не равно доказательству, частота не равна авторитету, производная память не равна доказательству.

## Текущее состояние кода (2026-12-17)

- `core/` — 59 Python-файлов, включая `__init__.py`: verifier, Observer, provenance, access gates, erasure, жизненный цикл памяти, model policy, Agent v6, stage log и точечные контракты.
- `core/verifier.py` — детерминированная проверка цитат и ответов. Без NLI-проверяющего парафраз и подмена сущности закрываются честным `UNKNOWN`, а не ложным `CONFIRMED`. NLI hook есть, но семантический NLI verifier в runtime не подключён.
- `core/observer.py` — планирование и контекст Observer. `core/observer_stage_log.py` — append-only журнал этапов рассуждения с хэш-цепочкой; контур песочницы, в runtime Agent v6 не подключён.
- `core/crystal_titan_mentaury_contracts.py` — точечные контракты: Crystal span+hash provenance, Titan planner budget/VoI, Mentaury EPR active doubt. Протестированы в песочнице; в runtime не подключены.
- `tests/` — 1084 файлов `test_*.py` на момент снимка; `tests/contract_suite.txt` перечисляет 1067 contract-файлов (числа двигаются, пока параллельные циклы песочницы добавляют тесты).
- Сбор тестов 2026-12-17: **43 734 теста собрано**.
- Проверка lab 2026-12-17: **311 passed** (`make test-lab`, LadybugDB + SQLite).
- Точечная проверка: suite guard + контракты Crystal/Titan/Mentaury + Observer stage log — **27 passed**.
- Последний полный contract-прогон перед этим снимком (2026-12-17): **42 450 passed / 1 failed**; полный зелёный прогон для этого снимка **не заявляется**.

## Честные границы

- Семантического verifier/NLI в runtime пока нет; детерминированный verifier воздерживается там, где смысл нельзя доказать.
- Observer stage log и контракты Crystal/Titan/Mentaury — контуры песочницы, не runtime-пути.
- Same-script homoglyph skeletons и эвристика caps остаются областями суждения.
- Большие корпуса экспериментов, PDF, дампы ответов моделей, checkpoint-архивы, кэши, виртуальные окружения и бинарные артефакты не входят в снимок кода; небольшие текстовые дизайны и отчёты экспериментов включены там, где перечислены.

## 💾 Видимость сохранения (persist outcome)

Каждая фоновая запись получает `persist_id`; её `persist_status` — один из `pending`, `persisted`, `partial`, `unconfirmed`, `failed`, `unknown`. `unknown` и `unconfirmed` — не успех и не доказательство отсутствия данных. Счётчики длинного документа включают `chunks`, `added`, `skipped_existing`, `skipped_claim_held`, `unconfirmed_existing`, `unconfirmed_writes`, `failed_chunks`, `degraded_chunks`.

## MCP: строгий режим read receipt

По умолчанию для совместимости `FRACTAL_MCP_REQUIRE_READ_RECEIPT=0`. При включении владельцем `FRACTAL_MCP_REQUIRE_READ_RECEIPT=1` каждая запись `memory.remember` и `memory.upload` требует валидный read receipt, включая отдельные заметки; старые клиенты без receipt получат отказ. См. [MCP usage](docs/MCP_USAGE.md).

## Ограниченная политика retrieval

Маршрутизация поиска — GraphRAG-inspired, режимы `auto`, `local`, `global`, `drift` поверх того же графа памяти, а не второй retrieval engine. Microsoft GraphRAG / KAG / CAG — исследовательские ориентиры, не параллельные активные pipeline. См. [GRAPHRAG_RETRIEVAL.md](docs/GRAPHRAG_RETRIEVAL.md).

## Запуск тестов

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-lab.txt
make test-lab PYTHON=.venv/bin/python
make test-contracts PYTHON=.venv/bin/python
make test-collect PYTHON=.venv/bin/python
```

## Карта документации

- [Обзор системы](SYSTEM_OVERVIEW.md)
- [Вход для ИИ и агентов](docs/ai/README.md)
- [Журнал проекта](docs/PROJECT_JOURNAL.md)
- [Observer stage log](docs/OBSERVER_STAGE_LOG_QWEN_2026-12-16.md)
- [Отчёт cross-check DeepSeek/Luna](experiments/deepseek-luna-crosscheck-2026-12-16/REPORT.md)
- [Дизайн environment-vs-bare](experiments/environment-vs-bare-scaling-2026-12-16/DESIGN.md)

Зафиксированный логотип проекта не изменён.
