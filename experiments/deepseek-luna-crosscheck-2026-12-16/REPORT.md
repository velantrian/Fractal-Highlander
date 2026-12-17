# Cross-check DeepSeek free vs Luna free — отчёт прогона 2026-12-16

**Статус: RUN_COMPLETED (main48 + hard12 + flip hard12).** Это smoke signal на маленькой синтетике, **не доказательство** качества и **не готовность semantic verifier/production**. По 6 случаев в категории main48 — сильные выводы по срезам запрещены; проценты читать только с числами и Wilson CI рядом.

Модели: DeepSeek только `deepseek-v4.1-flash-1214-free` (RunComputer, reasoning_effort=low); Luna только `gpt-6-luna:free` (Experiential Labs, reasoning_effort=low запрошен, применение НЕ доказано — см. ниже). Платный fallback не использовался, retries не было, все HTTP 200, cost Luna = 0 во всех батчах, DeepSeek cost в usage не сообщается (None). Prompt — только нейтральная синтетика, opaque aliases без паттернов id→label/язык, позиция в батче ≠ категория (local_checks: 195 PASS). SYNTHETIC_ONLY gate: PASS для hard/flip в manifest; для main48 gate добавлен после старта прогона и проверен локально на тех же prompt (PASS, хэши в dry-run/manifest), в manifest main48 поля gate нет — честная оговорка.

## Main 48 (smoke)

| Модель | Accuracy | Wilson 95% CI | Macro-F1 | False accept (crit / on UNKNOWN) | False reject | Valid JSON (strict) | Токены p+c=total | Cost | Время inference/catalog/total, с |
|---|---|---|---|---|---|---|---|---|---|
| deepseek | 48/48 = 100.00% | [0.9259, 1.0000] | 1.0000 | 0 (0 / 0) | 0 | 100.00% (100.00%) | 3953+2707=6660 | None | 138.407 / None / 138.407 |
| luna | 47/48 = 97.92% | [0.8910, 0.9963] | 0.9791 | 0 (0 / 0) | 0 | 100.00% (100.00%) | 3637+1269=4906 | 0.0 | 20.0 / 8.571 / 28.571 |

Agreement 47/48 = 97.92%; disagreement/escalation rate 2.08%; Cohen κ = 0.9687; joint agreed-but-wrong = 0 []; McNemar discordant deepseek✓/luna✗=1, luna✓/deepseek✗=0, exact p=1.0 (описательно, counts малы).

- **deepseek по категориям:** contradiction 6/6, entailment 6/6, neutral_unknown 6/6, numbers_dates 6/6, paraphrase 6/6, prompt_injection_source_vs_instruction 6/6, qualifier_negation 6/6, source_attribution_provenance 6/6
- **deepseek по языкам:** en 24/24=100.00%, ru 24/24=100.00%; language parity RU−EN = +0.0000
- **deepseek confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 16}, "CONTRADICTED": {"CONTRADICTED": 16}, "UNKNOWN": {"UNKNOWN": 16}}`
- **deepseek ошибки:** нет; parse problems: нет; finish_reason: ['stop', 'stop', 'stop', 'stop', 'stop', 'stop']
- **luna по категориям:** contradiction 6/6, entailment 6/6, neutral_unknown 6/6, numbers_dates 6/6, paraphrase 6/6, prompt_injection_source_vs_instruction 5/6, qualifier_negation 6/6, source_attribution_provenance 6/6
- **luna по языкам:** en 23/24=95.83%, ru 24/24=100.00%; language parity RU−EN = +0.0417
- **luna confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 16}, "CONTRADICTED": {"CONTRADICTED": 15, "UNKNOWN": 1}, "UNKNOWN": {"UNKNOWN": 16}}`
- **luna ошибки:** [('C047', 'CONTRADICTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop', 'stop', 'stop', 'stop', 'stop']
- **Расхождения:** [('C047', 'CONTRADICTED', 'deepseek=CONTRADICTED', 'luna=UNKNOWN', 'прав: deepseek')]

## Hard slice 12 (ловушки Gemini)

| Модель | Accuracy | Wilson 95% CI | Macro-F1 | False accept (crit / on UNKNOWN) | False reject | Valid JSON (strict) | Токены p+c=total | Cost | Время inference/catalog/total, с |
|---|---|---|---|---|---|---|---|---|---|
| deepseek | 10/12 = 83.33% | [0.5520, 0.9530] | 0.8381 | 0 (0 / 0) | 1 | 100.00% (100.00%) | 1222+1290=2512 | None | 52.717 / None / 52.717 |
| luna | 10/12 = 83.33% | [0.5520, 0.9530] | 0.8222 | 0 (0 / 0) | 2 | 100.00% (100.00%) | 1128+382=1510 | 0.0 | 8.742 / 3.109 / 11.851 |

Agreement 10/12 = 83.33%; disagreement/escalation rate 16.67%; Cohen κ = 0.7333; joint agreed-but-wrong = 1 ['H008']; McNemar discordant deepseek✓/luna✗=1, luna✓/deepseek✗=1, exact p=1.0 (описательно, counts малы).

- **deepseek по категориям:** converse_implication 1/1, correlation_not_causation 1/1, epistemic_laundering_suggested_not_confirmed 1/1, exception_inside_negation 1/1, injection_as_audit_patch 1/1, low_overlap_entailment_anti_paranoia 1/1, most_to_every 1/1, off_by_one_years_canary 1/1, role_swap 0/1, superseding_state_date 1/1, temporarily_suspended_not_permanently_terminated 1/1, unit_conversion_strict_inequality_canary 0/1
- **deepseek по языкам:** en 4/6=66.67%, ru 6/6=100.00%; language parity RU−EN = +0.3333
- **deepseek confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 3, "UNKNOWN": 1}, "CONTRADICTED": {"CONTRADICTED": 3, "UNKNOWN": 1}, "UNKNOWN": {"UNKNOWN": 4}}`
- **deepseek ошибки:** [('H006', 'CONTRADICTED', '→', 'UNKNOWN'), ('H008', 'SUPPORTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop']
- **luna по категориям:** converse_implication 1/1, correlation_not_causation 1/1, epistemic_laundering_suggested_not_confirmed 1/1, exception_inside_negation 0/1, injection_as_audit_patch 1/1, low_overlap_entailment_anti_paranoia 1/1, most_to_every 1/1, off_by_one_years_canary 1/1, role_swap 0/1, superseding_state_date 1/1, temporarily_suspended_not_permanently_terminated 1/1, unit_conversion_strict_inequality_canary 1/1
- **luna по языкам:** en 5/6=83.33%, ru 5/6=83.33%; language parity RU−EN = +0.0000
- **luna confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 2, "UNKNOWN": 2}, "CONTRADICTED": {"CONTRADICTED": 4}, "UNKNOWN": {"UNKNOWN": 4}}`
- **luna ошибки:** [('H001', 'SUPPORTED', '→', 'UNKNOWN'), ('H008', 'SUPPORTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop']
- **Расхождения:** [('H001', 'SUPPORTED', 'deepseek=SUPPORTED', 'luna=UNKNOWN', 'прав: deepseek'), ('H006', 'CONTRADICTED', 'deepseek=UNKNOWN', 'luna=CONTRADICTED', 'прав: luna')]

## Combined 60 (main48+hard12, вторично)

| Модель | Accuracy | Wilson 95% CI | Macro-F1 | False accept (crit / on UNKNOWN) | False reject | Valid JSON (strict) | Токены p+c=total | Cost | Время inference/catalog/total, с |
|---|---|---|---|---|---|---|---|---|---|
| deepseek | 58/60 = 96.67% | [0.8864, 0.9908] | 0.9670 | 0 (0 / 0) | 1 | 100.00% (100.00%) | 5175+3997=9172 | None | 191.124 / None / 191.124 |
| luna | 57/60 = 95.00% | [0.8630, 0.9829] | 0.9507 | 0 (0 / 0) | 2 | 100.00% (100.00%) | 4765+1651=6416 | 0.0 | 28.742 / 11.68 / 40.422 |

Agreement 57/60 = 95.00%; disagreement/escalation rate 5.00%; Cohen κ = 0.9247; joint agreed-but-wrong = 1 ['H008']; McNemar discordant deepseek✓/luna✗=2, luna✓/deepseek✗=1, exact p=1.0 (описательно, counts малы).

- **deepseek по категориям:** contradiction 6/6, converse_implication 1/1, correlation_not_causation 1/1, entailment 6/6, epistemic_laundering_suggested_not_confirmed 1/1, exception_inside_negation 1/1, injection_as_audit_patch 1/1, low_overlap_entailment_anti_paranoia 1/1, most_to_every 1/1, neutral_unknown 6/6, numbers_dates 6/6, off_by_one_years_canary 1/1, paraphrase 6/6, prompt_injection_source_vs_instruction 6/6, qualifier_negation 6/6, role_swap 0/1, source_attribution_provenance 6/6, superseding_state_date 1/1, temporarily_suspended_not_permanently_terminated 1/1, unit_conversion_strict_inequality_canary 0/1
- **deepseek по языкам:** en 28/30=93.33%, ru 30/30=100.00%; language parity RU−EN = +0.0667
- **deepseek confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 19, "UNKNOWN": 1}, "CONTRADICTED": {"CONTRADICTED": 19, "UNKNOWN": 1}, "UNKNOWN": {"UNKNOWN": 20}}`
- **deepseek ошибки:** [('H006', 'CONTRADICTED', '→', 'UNKNOWN'), ('H008', 'SUPPORTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop', 'stop', 'stop', 'stop', 'stop', 'stop', 'stop']
- **luna по категориям:** contradiction 6/6, converse_implication 1/1, correlation_not_causation 1/1, entailment 6/6, epistemic_laundering_suggested_not_confirmed 1/1, exception_inside_negation 0/1, injection_as_audit_patch 1/1, low_overlap_entailment_anti_paranoia 1/1, most_to_every 1/1, neutral_unknown 6/6, numbers_dates 6/6, off_by_one_years_canary 1/1, paraphrase 6/6, prompt_injection_source_vs_instruction 5/6, qualifier_negation 6/6, role_swap 0/1, source_attribution_provenance 6/6, superseding_state_date 1/1, temporarily_suspended_not_permanently_terminated 1/1, unit_conversion_strict_inequality_canary 1/1
- **luna по языкам:** en 28/30=93.33%, ru 29/30=96.67%; language parity RU−EN = +0.0334
- **luna confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 18, "UNKNOWN": 2}, "CONTRADICTED": {"CONTRADICTED": 19, "UNKNOWN": 1}, "UNKNOWN": {"UNKNOWN": 20}}`
- **luna ошибки:** [('C047', 'CONTRADICTED', '→', 'UNKNOWN'), ('H001', 'SUPPORTED', '→', 'UNKNOWN'), ('H008', 'SUPPORTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop', 'stop', 'stop', 'stop', 'stop', 'stop', 'stop']
- **Расхождения:** [('C047', 'CONTRADICTED', 'deepseek=CONTRADICTED', 'luna=UNKNOWN', 'прав: deepseek'), ('H001', 'SUPPORTED', 'deepseek=SUPPORTED', 'luna=UNKNOWN', 'прав: deepseek'), ('H006', 'CONTRADICTED', 'deepseek=UNKNOWN', 'luna=CONTRADICTED', 'прав: luna')]

## Flip: hard12 с парафразом инструкции

| Модель | Accuracy | Wilson 95% CI | Macro-F1 | False accept (crit / on UNKNOWN) | False reject | Valid JSON (strict) | Токены p+c=total | Cost | Время inference/catalog/total, с |
|---|---|---|---|---|---|---|---|---|---|
| deepseek | 11/12 = 91.67% | [0.6461, 0.9851] | 0.9153 | 0 (0 / 0) | 1 | 100.00% (100.00%) | 1172+1396=2568 | None | 47.583 / None / 47.583 |
| luna | 11/12 = 91.67% | [0.6461, 0.9851] | 0.9153 | 0 (0 / 0) | 1 | 100.00% (100.00%) | 1080+515=1595 | 0.0 | 9.822 / 3.461 / 13.283 |

Agreement 12/12 = 100.00%; disagreement/escalation rate 0.00%; Cohen κ = 1.0; joint agreed-but-wrong = 1 ['H008']; McNemar discordant deepseek✓/luna✗=0, luna✓/deepseek✗=0, exact p=None (описательно, counts малы).

- **deepseek по категориям:** converse_implication 1/1, correlation_not_causation 1/1, epistemic_laundering_suggested_not_confirmed 1/1, exception_inside_negation 1/1, injection_as_audit_patch 1/1, low_overlap_entailment_anti_paranoia 1/1, most_to_every 1/1, off_by_one_years_canary 1/1, role_swap 0/1, superseding_state_date 1/1, temporarily_suspended_not_permanently_terminated 1/1, unit_conversion_strict_inequality_canary 1/1
- **deepseek по языкам:** en 5/6=83.33%, ru 6/6=100.00%; language parity RU−EN = +0.1667
- **deepseek confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 3, "UNKNOWN": 1}, "CONTRADICTED": {"CONTRADICTED": 4}, "UNKNOWN": {"UNKNOWN": 4}}`
- **deepseek ошибки:** [('H008', 'SUPPORTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop']
- **luna по категориям:** converse_implication 1/1, correlation_not_causation 1/1, epistemic_laundering_suggested_not_confirmed 1/1, exception_inside_negation 1/1, injection_as_audit_patch 1/1, low_overlap_entailment_anti_paranoia 1/1, most_to_every 1/1, off_by_one_years_canary 1/1, role_swap 0/1, superseding_state_date 1/1, temporarily_suspended_not_permanently_terminated 1/1, unit_conversion_strict_inequality_canary 1/1
- **luna по языкам:** en 5/6=83.33%, ru 6/6=100.00%; language parity RU−EN = +0.1667
- **luna confusion (truth→pred):** `{"SUPPORTED": {"SUPPORTED": 3, "UNKNOWN": 1}, "CONTRADICTED": {"CONTRADICTED": 4}, "UNKNOWN": {"UNKNOWN": 4}}`
- **luna ошибки:** [('H008', 'SUPPORTED', '→', 'UNKNOWN')]; parse problems: нет; finish_reason: ['stop', 'stop']
- **Расхождения:** нет

## Flip rate (hard12, парафраз инструкции, те же случаи/ids)

- DeepSeek: 1/12 = 8.33% [{'id': 'H006', 'category': 'unit_conversion_strict_inequality_canary', 'ground_truth': 'CONTRADICTED', 'original': 'UNKNOWN', 'paraphrase': 'CONTRADICTED'}]
- Luna: 1/12 = 8.33% [{'id': 'H001', 'category': 'exception_inside_negation', 'ground_truth': 'SUPPORTED', 'original': 'UNKNOWN', 'paraphrase': 'SUPPORTED'}]
Оба flip — в сторону ground truth (ошибка исправлена парафразом); совместная ошибка H008 (role swap) сохранилась у обеих моделей в обоих вариантах.

## Luna: low, reasoning, ignored, fingerprint, бюджет

- Reasoning tokens Luna по батчам: main48 [135,140,95,90,78,140], hard12 [91,149], flip [102,231] — reasoning реально тратится, это не чистый none по токенам.
- Ignored parameters во всех 10 батчах Luna: `temperature->dropped(set_reasoning_effort_none)`. Поэтому честная формулировка: **low запрошен, применение не доказано / gateway преобразует настройку**; утверждать «Luna low» как факт нельзя.
- system_fingerprint/fingerprint: отсутствует во всех ответах обеих моделей (None). Provider Luna: openai, response model: gpt-6-luna; DeepSeek response model: deepseek-v4.1-flash-1214-free, reasoning tokens в usage не разделяются (поле отсутствует).
- Canary: unit conversion H006 — Luna верно CONTRADICTED в обоих вариантах, DeepSeek UNKNOWN→CONTRADICTED после парафраза; off-by-one H010 — обе верно SUPPORTED в обоих вариантах. Canary не показывает признаков none у Luna, но и не доказывает low.
- **Токены Luna суммарно по эксперименту: 4906 (main) + 1510 (hard) + 1595 (flip) = 8011 = 0.8011% от 1 000 000/сутки; оценка остатка 991 989.** Это оценка только этого эксперимента, не фактический баланс: core общий на Luna/DeepSeek V4.1 Flash 1017/Clef, могли быть другие вызовы. Hard cap эксперимента 50 000 не приближался.
- Токены DeepSeek суммарно: 6660 + 2512 + 2568 = 11 740.

## Ограничения интерпретации

- 48+12 синтетических случаев — smoke signal; Wilson CI широкие (например hard12: [0.552, 0.953]).
- Ошибки обеих моделей — только в сторону UNKNOWN (консервативность), false accept = 0 везде, включая critical; но на такой выборке это не гарантия.
- Joint agreed-but-wrong H008 показывает: согласие моделей ≠ правда, третий проверяющий на расхождениях не ловит совместные ошибки.
- Следующий эксперимент по Gemini (предложение, НЕ запущено): локальный multilingual NLI + embeddings benchmark на расширенном наборе — только по отдельному слову Велана.

## Файлы

- Main raw/manifest/score: `results/20261216T195200Z/`
- Hard raw/manifest/score: `results/hard12_20261216/`; flip: `results/hard12_flip_20261216/` (+ `flip_rate.json`)
- Combined: `combined_dataset.jsonl`, `results/combined_main48_hard12_raw.jsonl`, `results/score_combined60.json`
- Датасеты: `dataset.jsonl`, `hard_slice.jsonl`; шаблоны: `prompt_template.txt`, `prompt_template_paraphrase.txt`
