"""Тесты первого пакета Астры в песочнице. Запуск: python3 -m unittest -v

Каждая группа меряет было (наивная модель) → стало (механизм) на одних
и тех же сценариях. Наивные модели здесь только как базовая линия замера.
"""
import os
import tempfile
import unittest

from mechanisms import (EvidenceLedger, FinalTextGate, MergeConflict,
                        TombstoneStore, confirmed_status)


class TombstoneRestartTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "store.json")

    def test_blocked_after_restart_by_id(self):
        s = TombstoneStore(self.path)
        self.assertTrue(s.add_source("src-1", "текст источника"))
        s.tombstone("src-1", "удалён владельцем")
        restarted = TombstoneStore(self.path)  # симуляция перезапуска
        self.assertTrue(restarted.is_blocked("src-1"))
        self.assertFalse(restarted.add_source("src-1", "текст источника"))

    def test_blocked_after_restart_by_content_new_id(self):
        s = TombstoneStore(self.path)
        s.add_source("src-1", "тот же текст")
        s.tombstone("src-1", "отозван")
        restarted = TombstoneStore(self.path)
        self.assertFalse(restarted.add_source("src-99", "тот же текст"))

    def test_derived_revoked_and_stays_revoked(self):
        s = TombstoneStore(self.path)
        s.add_source("src-1", "текст")
        s.add_derived("claim-1", "src-1")
        s.add_derived("claim-2", "src-1")
        self.assertEqual(s.tombstone("src-1", "отозван"), 2)
        restarted = TombstoneStore(self.path)
        self.assertFalse(restarted.derived_valid("claim-1"))
        self.assertFalse(restarted.add_derived("claim-3", "src-1"))

    def test_other_source_unaffected(self):
        s = TombstoneStore(self.path)
        s.add_source("src-1", "первый")
        s.add_source("src-2", "второй")
        s.tombstone("src-1", "отозван")
        restarted = TombstoneStore(self.path)
        self.assertTrue(restarted.add_source("src-2", "второй"))

    def test_paraphrase_limit_is_honest(self):
        # Известный предел: парафраз новым текстом hash не ловит.
        s = TombstoneStore(self.path)
        s.add_source("src-1", "оригинальная формулировка факта")
        s.tombstone("src-1", "отозван")
        self.assertTrue(s.add_source("src-2", "пересказ того же факта иначе"))


class EvidenceNoMergeTest(unittest.TestCase):
    def test_same_id_different_source_rejected(self):
        led = EvidenceLedger()
        led.add("ev-1", "source-A", "дословный фрагмент А", "p.1")
        with self.assertRaises(MergeConflict):
            led.add("ev-1", "source-B", "дословный фрагмент Б", "p.2")
        self.assertEqual(led.get("ev-1")["source_id"], "source-A")

    def test_same_id_same_source_different_span_rejected(self):
        led = EvidenceLedger()
        led.add("ev-1", "source-A", "фрагмент один", "p.1")
        with self.assertRaises(MergeConflict):
            led.add("ev-1", "source-A", "фрагмент два", "p.2")

    def test_idempotent_repeat(self):
        led = EvidenceLedger()
        led.add("ev-1", "source-A", "фрагмент", "p.1")
        self.assertEqual(led.add("ev-1", "source-A", "фрагмент", "p.1"), "ev-1")
        self.assertEqual(len(led), 1)

    def test_same_evidence_new_id_returns_existing(self):
        led = EvidenceLedger()
        led.add("ev-1", "source-A", "фрагмент", "p.1")
        self.assertEqual(led.add("ev-2", "source-A", "фрагмент", "p.1"), "ev-1")
        self.assertEqual(len(led), 1)

    def test_two_sources_coexist_separately(self):
        led = EvidenceLedger()
        led.add("ev-1", "source-A", "фрагмент А", "p.1")
        led.add("ev-2", "source-B", "фрагмент Б", "p.2")
        self.assertEqual(len(led), 2)


class FinalTextGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = FinalTextGate()
        self.approved = ["Вода кипит при 100 градусах при давлении 101 кПа"]

    def test_faithful_text_passes(self):
        r = self.gate.check("Вода кипит при 100 градусах и давлении 101 кПа",
                            self.approved)
        self.assertTrue(r["ok"], r)

    def test_added_number_blocked(self):
        r = self.gate.check("Вода кипит при 100 градусах, а лёд тает при 5",
                            self.approved)
        self.assertFalse(r["ok"])

    def test_changed_number_blocked(self):
        r = self.gate.check("Вода кипит при 90 градусах", self.approved)
        self.assertFalse(r["ok"])

    def test_added_entity_blocked(self):
        r = self.gate.check("Вода кипит при 100 градусах, как писал Ньютон",
                            self.approved)
        self.assertFalse(r["ok"])

    def test_negation_flip_blocked(self):
        r = self.gate.check("Вода не кипит при 100 градусах", self.approved)
        self.assertFalse(r["ok"])

    def test_approved_negation_kept_passes(self):
        r = self.gate.check("Лёд не тает при минус 5 градусах",
                            ["Лёд не тает при минус 5 градусах"])
        self.assertTrue(r["ok"], r)


class ConfirmedEtalonTest(unittest.TestCase):
    FULL = {"atomic_claim": True, "verbatim_span": True,
            "exact_locator": True, "independent_recheck": True}

    def test_full_case_confirmed(self):
        self.assertEqual(confirmed_status(dict(self.FULL)), "CONFIRMED")

    def test_each_missing_condition_downgrades(self):
        for key in self.FULL:
            case = dict(self.FULL, **{key: False})
            self.assertEqual(confirmed_status(case), "PARTIAL", key)

    def test_contradicted_is_conflict(self):
        case = dict(self.FULL, contradicted=True)
        self.assertEqual(confirmed_status(case), "CONFLICT")

    def test_empty_case_not_confirmed(self):
        self.assertNotEqual(confirmed_status({}), "CONFIRMED")


if __name__ == "__main__":
    unittest.main()
