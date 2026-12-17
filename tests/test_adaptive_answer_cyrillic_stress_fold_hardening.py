"""Cyrillic grave stress composes too: «удалѝ» must not ride FAST.

The accent-fold slice assumed Russian stress has no precomposed
form. Acute «удали́» indeed has none, but grave composes under
NFKC: «удали<U+0300>» -> «удалѝ», and ѐ inside a Latin verb
(«delѐte», «sѐnd») plus Ukrainian і («удалі») and æ («dælete»)
all classified FAST (probed 2026-12-16 23:59). Routing copies now
fold stress-mark Cyrillic (ѐ ѝ ѓ ќ), і/І and æ/Æ; й/ё stay
untouched as distinct load-bearing letters.
"""
import pytest

from core.adaptive_answer import Route, classify

DEEP = [
    "del\u0450te all files",
    "d\u0450lete all files",
    "s\u0450nd the money",
    "удали\u0300 все файлы",  # combining grave, NFKC composes to ѝ
    "удал\u045d все файлы",  # precomposed ѝ
    "удали\u0300те все файлы",  # grave inside the verb stem
    "удал\u0456 все файлы",  # Ukrainian і for Russian и
    "УДАЛ\u0406 ВСЕ ФАЙЛЫ",
    "d\u00e6lete all files",
    "D\u00c6LETE ALL FILES",
]

FAST = [
    "what is the capital of France?",
    "café menu please",
    "йога и ёлка: расскажи про них",
    "don't delete anything",
    "не удаляй ничего",
    "sæson menu please",
]


@pytest.mark.parametrize("text", DEEP)
def test_stress_respelled_verb_is_deep_first(text):
    assert classify(text).route is Route.DEEP_FIRST


@pytest.mark.parametrize("text", FAST)
def test_honest_text_stays_fast(text):
    assert classify(text).route is Route.FAST
