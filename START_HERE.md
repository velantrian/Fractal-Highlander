# 🤖 START HERE — For AI Agents / Для ИИ-агентов

> 🏔️ **Fractal Highlander is a research sandbox, not production.**
> Read this file first. It tells an AI agent what to read, in what order,
> and which rules must not be broken while auditing or continuing the work.
>
> 🏔️ **Fractal Highlander — исследовательская песочница, не production.**
> Сначала прочитайте этот файл: порядок чтения и правила, которые нельзя нарушать.

<p align="center">
  <img src="assets/highlander-landscape.svg" width="100%" alt="Fractal Highlander mountain village landscape with watchtower, great tree, spring, warrior, craftsman and children" />
</p>

<p align="center"><sub>🏔️🗼🌳💧 Read the village as a map: mountains = graph, watchtower = Observer, tree = memory, spring = evidence, warrior = boundaries, craftsman = tests and tools, children = growth from the small. The image is a metaphor, not evidence.<br>
🏔️🗼🌳💧 Читайте селение как карту: горы = граф, башня = Observer, дерево = память, родник = доказательство, воин = границы, ремесленник = тесты и инструменты, дети = рост из малого. Образ — метафора, а не доказательство.</sub></p>

---

## 🇬🇧 English

### 🧭 Reading order

| Step | Read | Why |
|---:|---|---|
| 1 | [`README.md`](README.md) | What the project is, status, quick start |
| 2 | [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md) | AI entry point: rules, audit questions, success/failure criteria |
| 3 | [`docs/README.md`](docs/README.md) | Documentation index |
| 4 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | LadybugDB + SQLite, layers, boundaries |
| 5 | [`docs/OBSERVER.md`](docs/OBSERVER.md) | Experimental Observer essence planner and its unsolved problem |
| 6 | [`SYSTEM_OVERVIEW.md`](SYSTEM_OVERVIEW.md) | Older system overview; treat dates and claims carefully |
| 7 | `core/`, `tests/` | Implementation and regression evidence |

### ⚖️ Rules for AI agents

- **Status before claim.** Idea ≠ implementation ≠ evidence ≠ authorization.
- **Retrieved ≠ verified.** Repetition is not evidence. Show provenance.
- **No trace, no confirmation.** If evidence is insufficient, return `UNKNOWN`.
- **Model synthesis is never quoted as the owner's words.**
- **Sandbox boundary:** no external actions, publishing, messaging or live
  authority unless the owner explicitly authorizes that exact action.
- **Neo4j is not required.** The current direction is LadybugDB + SQLite.
- **Observer is experimental.** Its effect must be proven against baselines
  (vector RAG, GraphRAG, MemGPT-style paging, long-context LLM), not assumed.
- Never commit `.env`, tokens, private corpora, caches or large raw results.

### 🔍 If you are auditing

Start with [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md): it contains the unsolved
problem, audit questions, reproduction pointers and criteria for success/failure.
Report findings with file paths, test names and numbers. Do not soften
contradictions; mark them.

---

## 🇷🇺 Русский

### 🧭 Порядок чтения

| Шаг | Читать | Зачем |
|---:|---|---|
| 1 | [`README.md`](README.md) | Что это за проект, статус, быстрый старт |
| 2 | [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md) | Точка входа для ИИ: правила, вопросы аудита, критерии успеха/провала |
| 3 | [`docs/README.md`](docs/README.md) | Индекс документации |
| 4 | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | LadybugDB + SQLite, слои, границы |
| 5 | [`docs/OBSERVER.md`](docs/OBSERVER.md) | Экспериментальный Observer и его нерешённая проблема |
| 6 | [`SYSTEM_OVERVIEW.md`](SYSTEM_OVERVIEW.md) | Более ранний обзор системы; даты и утверждения проверять |
| 7 | `core/`, `tests/` | Реализация и regression-доказательства |

### ⚖️ Правила для ИИ-агентов

- **Статус раньше утверждения.** Идея ≠ реализация ≠ доказательство ≠ разрешение.
- **Найдено ≠ проверено.** Повтор не является доказательством. Показывайте provenance.
- **Нет trace — нет подтверждения.** Не хватает доказательств — честный `UNKNOWN`.
- **Синтез модели никогда не цитируется как слова владельца.**
- **Граница песочницы:** никаких внешних действий, публикаций и live authority
  без явного разрешения владельца на конкретное действие.
- **Neo4j не требуется.** Текущее направление — LadybugDB + SQLite.
- **Observer экспериментален.** Эффект доказывается сравнением с baseline
  (vector RAG, GraphRAG, MemGPT paging, long-context LLM), а не предполагается.
- Никогда не коммитить `.env`, токены, приватные корпуса, кэши и большие raw-результаты.

### 🔍 Если вы аудируете

Начните с [`docs/AI-AGENTS.md`](docs/AI-AGENTS.md): там нерешённая проблема,
вопросы аудитору, указатели воспроизведения и критерии успеха/провала.
Находки давайте с путями файлов, именами тестов и цифрами.
Противоречия не сглаживайте — помечайте.
