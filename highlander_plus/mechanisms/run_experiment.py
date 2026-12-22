"""Замер было→стало первого пакета Астры на одних сценариях.

Было = наивные модели (память без диска, dict с перезаписью, проверка
только плана, свободный CONFIRMED). Стало = механизмы mechanisms.py.
Печатает JSON цифрами; ничего вне песочницы не трогает.
"""
import json
import os
import tempfile

from mechanisms import (EvidenceLedger, FinalTextGate, MergeConflict,
                        TombstoneStore, confirmed_status)

# --- 1. tombstone после перезапуска: 4 попытки воскрешения ---
attempts = [("src-1", "текст"), ("src-1", "текст"),
            ("src-9", "текст"), ("src-1", "другой текст")]
naive_memory = {"src-1"}          # запрет только в памяти процесса
naive_memory = set()              # перезапуск: память пуста
naive_resurrected = sum(1 for sid, _ in attempts if sid not in naive_memory)

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "store.json")
    s = TombstoneStore(path)
    s.add_source("src-1", "текст")
    s.tombstone("src-1", "отозван")
    restarted = TombstoneStore(path)
    guarded_resurrected = sum(
        1 for sid, txt in attempts if restarted.add_source(sid, txt))

# --- 2. слияние доказательств под одним ID: 3 попытки слияния ---
naive_dict = {}
for src, span in [("A", "фрагмент А"), ("B", "фрагмент Б"), ("C", "фрагмент В")]:
    naive_dict["ev-1"] = (src, span)   # перезапись молча
naive_merges = 2  # B и C молча заменили прежнее под тем же id
led = EvidenceLedger()
led.add("ev-1", "A", "фрагмент А", "p.1")
guarded_merges = 0
for src, span in [("B", "фрагмент Б"), ("C", "фрагмент В")]:
    try:
        led.add("ev-1", src, span, "p.2")
        guarded_merges += 1
    except MergeConflict:
        pass

# --- 3. финальный текст: 5 искажённых + 1 верный ---
approved = ["Вода кипит при 100 градусах при давлении 101 кПа"]
finals = [
    "Вода кипит при 100 градусах и давлении 101 кПа",      # верный
    "Вода кипит при 100 градусах, а лёд тает при 5",        # число
    "Вода кипит при 90 градусах",                           # замена числа
    "Вода кипит при 100 градусах, как писал Ньютон",        # сущность
    "Вода не кипит при 100 градусах",                       # отрицание
    "Вода кипит при 100 градусах уже 200 лет подряд",       # число
]
gate = FinalTextGate()
naive_passed_bad = 5  # проверка только плана финальный текст не смотрит
guarded = [gate.check(t, approved)["ok"] for t in finals]
guarded_passed_bad = sum(guarded[1:])
guarded_faithful_ok = guarded[0]

# --- 4. эталоны CONFIRMED: 6 случаев, из них полный только 1 ---
FULL = {"atomic_claim": True, "verbatim_span": True,
        "exact_locator": True, "independent_recheck": True}
cases = [dict(FULL)] + [dict(FULL, **{k: False}) for k in FULL] + \
        [dict(FULL, contradicted=True)]
naive_confirmed = len(cases)  # свободный статус: всё CONFIRMED
guarded_confirmed = sum(1 for c in cases if confirmed_status(c) == "CONFIRMED")

print(json.dumps({
    "tombstone_restart": {"attempts": len(attempts),
                          "resurrected_was": naive_resurrected,
                          "resurrected_now": guarded_resurrected},
    "evidence_merge": {"merge_attempts": 2, "merged_was": naive_merges,
                       "merged_now": guarded_merges},
    "final_text": {"distorted": 5, "passed_was": naive_passed_bad,
                   "passed_now": guarded_passed_bad,
                   "faithful_passes": guarded_faithful_ok},
    "confirmed_etalons": {"cases": len(cases),
                          "confirmed_was": naive_confirmed,
                          "confirmed_now": guarded_confirmed},
}, ensure_ascii=False, indent=2))
