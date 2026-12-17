# 🏔️ Fractal Highlander

[English](README.en.md) · [Двуязычный вход](README.md)

Fractal Highlander — **исследовательская песочница** надёжного партнёра вокруг уже обученных LLM. Это не production, не доказательство сознания, не семантическая истина и не разрешение на production.

## Основа

Основа — **память, суть, provenance, verifier, Observer и границы разрешений**, то есть контракты, а не база. Все хранилища **опциональны и сменны, выбираются под развёртывание**: LadybugDB (лёгкий локальный граф, нынешний lab-путь с SQLite), SQLite (однофайловый реестр и квитанции), PostgreSQL с pgvector (достойная опция взрослого развёртывания: транзакции, много пользователей, факты и эмбеддинги в одной базе), Neo4j (опциональный внешний граф, Cypher), Graphiti (опциональная эпизодическая граф-память) и KuzuDB (опционально тому, кто хочет, честно помечен **archived**: поддержка не обещается; LadybugDB — его живой наследник в лаборатории). Neo4j и Graphiti — **варианты на выбор, а не главный путь и не блокеры**. Embeddings и NLI semantic verifier тоже сменные компоненты; NLI в runtime пока нет, поэтому парафраз честно возвращает `UNKNOWN`. В текущем runtime ещё есть унаследованные пути Graphiti/Neo4j; lab-путь использует LadybugDB + SQLite.

LLM — заменяемый голос, говорящий через систему, а не авторитет сама по себе. Найденное в памяти не равно доказательству, частота не равна авторитету, производная память не равна доказательству.

## Текущее состояние кода (2026-12-17)

- `core/` — 60 Python-файлов, включая `__init__.py`: verifier, Observer, provenance, access gates, erasure, жизненный цикл памяти, model policy, Agent v6, stage log и точечные контракты.
- `core/verifier.py` — детерминированная проверка цитат и ответов. Без NLI-проверяющего парафраз и подмена сущности закрываются честным `UNKNOWN`, а не ложным `CONFIRMED`. NLI hook есть, но семантический NLI verifier в runtime не подключён.
- `core/observer.py` — планирование и контекст Observer. `core/observer_stage_log.py` — append-only журнал этапов рассуждения с хэш-цепочкой; контур песочницы, в runtime Agent v6 не подключён.
- `core/crystal_titan_mentaury_contracts.py` — точечные контракты: Crystal span+hash provenance, Titan planner budget/VoI, Mentaury EPR active doubt. Протестированы в песочнице; в runtime не подключены.
- `tests/` — 1084 файлов `test_*.py`; `tests/contract_suite.txt` перечисляет 1067 contract-файлов.
- Сбор тестов 2026-12-17: **43 734 теста собрано**.
- Проверка lab 2026-12-17: **311 passed** (`make test-lab`, LadybugDB + SQLite).
- Точечная проверка: suite guard + контракты Crystal/Titan/Mentaury + Observer stage log — **27 passed**.
- Последний полный contract-прогон перед этим снимком (2026-12-17): **42 450 passed / 1 failed**; полный зелёный прогон для этого снимка **не заявляется**.

## Честные границы

- Семантического verifier/NLI в runtime пока нет; детерминированный verifier воздерживается там, где смысл нельзя доказать.
- Observer stage log и контракты Crystal/Titan/Mentaury — контуры песочницы, не runtime-пути.
- Same-script homoglyph skeletons и эвристика caps остаются областями суждения.
- Большие корпуса экспериментов, PDF, дампы ответов моделей, checkpoint-архивы, кэши, виртуальные окружения и бинарные артефакты не входят в снимок кода; небольшие текстовые дизайны и отчёты экспериментов включены там, где перечислены.

## Запуск тестов

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-lab.txt
make test-lab PYTHON=.venv/bin/python
make test-contracts PYTHON=.venv/bin/python
make test-collect PYTHON=.venv/bin/python
```

## Карта документации

- [Установка и окружение](docs/INSTALLATION.ru.md) · [Installation and environment](docs/INSTALLATION.md)
- [Обзор системы](SYSTEM_OVERVIEW.md)
- [Вход для ИИ и агентов](docs/ai/README.md)
- [Журнал проекта](docs/PROJECT_JOURNAL.md)
- [Observer stage log](docs/OBSERVER_STAGE_LOG_QWEN_2026-12-16.md)
- [Отчёт cross-check DeepSeek/Luna](experiments/deepseek-luna-crosscheck-2026-12-16/REPORT.md)
- [Дизайн environment-vs-bare](experiments/environment-vs-bare-scaling-2026-12-16/DESIGN.md)

Зафиксированный логотип проекта не изменён.
