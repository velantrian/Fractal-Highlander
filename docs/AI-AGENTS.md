# 🤖 AI Agents — Entry Point / Точка входа для ИИ-агентов

> Read [`../START_HERE.md`](../START_HERE.md) first.
> Сначала прочитайте [`../START_HERE.md`](../START_HERE.md).

---

## 🇬🇧 English

### 🎯 The unsolved problem

LLMs look at everything at once. They have no explicit observer module that
first understands the essence of a task, holds that essence, and only then
knows where to look. On long context and graph tasks this produces noise,
lost middle, guessed paths and false confidence.

**Hypothesis:** an external Observer — essence state (gist, goal, map/index,
open questions, contradictions, provenance) plus a planner that selects a
small evidence subgraph — can beat loading everything into context.

**Status:** experimental. A first `EssenceState + Planner` exists
(`core/observer.py`) with regression tests. Synthetic tests show a much
smaller context packet, but that is **not yet proof** on a real corpus with
a live LLM in the loop.

### 📚 Reading order

1. [`../START_HERE.md`](../START_HERE.md) — rules and boundaries
2. [`../README.md`](../README.md) — project, status, quick start
3. [`README.md`](README.md) — documentation index
4. [`ARCHITECTURE.md`](ARCHITECTURE.md) — LadybugDB + SQLite architecture
5. [`OBSERVER.md`](OBSERVER.md) — Observer design and open problem
6. `../core/observer.py`, `../tests/test_observer_experimental.py`

### 🔍 Audit questions

- Is the problem real, or is Observer just a renamed RAG planner?
- Where can gist drift, contradiction smoothing or retrieve noise enter?
- Is `UNKNOWN` calibrated, or does the planner abstain/confirm too easily?
- What head-to-head test would falsify the hypothesis?
- Which claims in README/docs exceed the test evidence?

### ✅ Success / ❌ failure criteria

- **Success:** on a real corpus, Observer beats vector RAG / GraphRAG /
  MemGPT-style paging / long-context baselines on accuracy at equal or
  smaller context, with zero added false confirmations.
- **Failure:** no meaningful gain after two honest iterations, or gains only
  on synthetic indexes. Then the line should be closed, not renamed.

### 🧪 Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
```

Contract and lab numbers in the README are sandbox measurements with dates,
not readiness percentages and not proof of consciousness or personality.

---

## 🇷🇺 Русский

### 🎯 Нерешённая проблема

LLM смотрят на всё сразу. У них нет явного модуля наблюдения, который сначала
понял общую суть задачи, держит эту суть и только потом знает, где смотреть.
На длинном контексте и графовых задачах это даёт шум, потерю середины,
угаданные пути и ложную уверенность.

**Гипотеза:** внешний Observer — essence state (суть, цель, карта/индекс,
открытые вопросы, противоречия, provenance) плюс planner, выбирающий маленький
подграф доказательств, — может обыграть загрузку всего в контекст.

**Статус:** экспериментально. Первый `EssenceState + Planner` есть
(`core/observer.py`) с regression-тестами. Синтетика показывает намного
меньший пакет контекста, но это **ещё не доказательство** на реальном корпусе
с живой LLM в контуре.

### 📚 Порядок чтения

1. [`../START_HERE.md`](../START_HERE.md) — правила и границы
2. [`../README.md`](../README.md) — проект, статус, быстрый старт
3. [`README.md`](README.md) — индекс документации
4. [`ARCHITECTURE.md`](ARCHITECTURE.md) — архитектура LadybugDB + SQLite
5. [`OBSERVER.md`](OBSERVER.md) — дизайн Observer и открытая проблема
6. `../core/observer.py`, `../tests/test_observer_experimental.py`

### 🔍 Вопросы аудитору

- Проблема реальна или Observer — просто переименованный RAG-planner?
- Где входят gist drift, сглаживание противоречий и шум retrieve?
- Калиброван ли `UNKNOWN`, или planner слишком легко воздерживается/подтверждает?
- Какой head-to-head тест опроверг бы гипотезу?
- Какие утверждения README/docs превышают тестовые доказательства?

### ✅ Критерии успеха / ❌ провала

- **Успех:** на реальном корпусе Observer обыгрывает vector RAG / GraphRAG /
  MemGPT paging / long-context baseline по точности при равном или меньшем
  контексте и без добавленных ложных подтверждений.
- **Провал:** нет значимого прироста после двух честных итераций или прирост
  только на синтетических индексах. Тогда линию закрывают, а не переименовывают.

### 🧪 Воспроизведение

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make test
```

Цифры contract и lab в README — измерения песочницы с датами, не проценты
готовности и не доказательство сознания или личности.
