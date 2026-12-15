# 👁️ Observer — Essence Module / Модуль наблюдения сути

🇬🇧 English · 🇷🇺 Русский · Status / Статус: **EXPERIMENTAL**

## 🇬🇧 English

Velan's idea, 2026-12-15: an LLM lacks an observing module that understands the overall essence, holds that essence, and knows where to look. Instead, the model looks at everything at once and loses the map in the details.

The Highlander Observer is that module **outside the weights**:

- `EssenceState` holds gist, goal, index/map, open questions, contradictions and provenance references.
- The planner selects a small set of places to look: subgraph, memory, document, operator or claim.
- Context budget and scope are explicit; irrelevant material is not loaded.
- The Observer selects where to look. It is not a truth authority and never confirms claims by itself.
- Verification still belongs to evidence and derivation trace.

The experiment must compare Observer-guided retrieval with ordinary retrieval on long-context and graph tasks: accuracy, context size, false confirmations and honest `UNKNOWN`. If the numbers do not improve, the line should be closed honestly.

## 🇷🇺 Русский

Идея Велана, 2026-12-15: LLM не хватает модуля наблюдения, который понял общую суть, держит эту суть и знает, где смотреть. Вместо этого модель сразу смотрит на всё и теряет карту в деталях.

Observer в Highlander — этот модуль **снаружи весов**:

- `EssenceState` держит суть, цель, индекс/карту, открытые вопросы, противоречия и ссылки provenance.
- Planner выбирает маленький набор мест, куда смотреть: подграф, память, документ, оператор или claim.
- Бюджет контекста и scope явные; нерелевантный материал не загружается.
- Observer выбирает, куда смотреть. Он не является авторитетом истины и никогда не подтверждает утверждения сам.
- Проверка по-прежнему принадлежит доказательствам и trace вывода.

Эксперимент должен сравнить Observer-guided retrieval с обычным retrieval на длинном контексте и графовых задачах: точность, размер контекста, ложные подтверждения и честный `UNKNOWN`. Если цифры не улучшаются, линию нужно честно закрыть.
