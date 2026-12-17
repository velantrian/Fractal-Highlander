"""Minimal deterministic verifier for adaptive answers (AS, 2026-12-15).

No model, no vibes: the only claims this verifier can confirm are exact
ones — numbers, ISO dates and quoted spans in the fast answer — and only
when every such claim appears verbatim (normalised) in evidence text the
caller supplies, e.g. the recalled memory context the answer was built
from. No evidence, no exact claims, or one unsupported claim all raise,
which ``verify_in_background`` records as UNKNOWN — never confirmed.
Unsupported is not the same as false, so this verifier never REJECTS or
CORRECTS; it confirms exact support or honestly abstains.

Compound exact claims stay whole (2026-12-15 hardening): a sign, percent,
fraction, range, time or dotted date is part of the claim, so "-5" is not
supported by "5", "1/2" / "12:30" / "10-20" are not supported by their
components scattered in the evidence, and "12" is not supported by "12%".
Splitting them confirmed answers the evidence never stated.

A bare number coinciding with an unrelated number in the evidence is
not support (2026-12-15 hardening): a numeric claim confirms only when
content words in its answer clause (``450 ответов``) also
appear, stem-matched, in the evidence clause stating the number
(two matches when the answer clause offers two anchor words). Every
occurrence in the answer must anchor, so one supported ``450`` cannot
carry a second, invented ``450``. A claim with no neighbouring content
word abstains. Residual limit: same-topic coincidence (the anchor word
near an unrelated same number) can still confirm; snippets are returned
so a human can see exactly what matched, and semantic verification
remains a later layer. Quoted spans stay verbatim-only: the quote
itself is the context.

The qualifier around a claim is part of the claim (2026-12-15
hardening): "не 450", "планируется 450", "возможно 450", "больше 450",
"до 450", "450 тысяч" and "раньше было 450" do not state the same fact
as a bare "450", in either direction, and a question states nothing.
The sentence carrying the number in the answer and the sentence
carrying it in the evidence must carry the same qualifier signature,
else abstain. A capitalised name in the answer (``Берлине``, ``Кариф``)
must also appear in the evidence: one true number must not carry an
invented city or person beside it into CONFIRMED.

Invisible glyphs state nothing (2026-12-15 hardening): a braille
blank, private-use or format character inside a word split it for
the tokeniser while rendering identically, so evidence reading
"н<invisible>е 450" (visually "не 450") confirmed the positive
answer, and "боль<invisible>ше" / "450 ты<invisible>сяч" hid their
qualifiers. Invisibles are stripped before any tokenising, on both
sides, so the checked text is the seen text. Numeric glyphs that
are not decimal digits (½, 10², Ⅻ, H₂O) are exact claims too:
extracting nothing for them let an invented fraction or exponent
ride on a neighbouring true number.
"""

from __future__ import annotations

import asyncio
import re
import unicodedata
from collections.abc import Awaitable, Callable

from core.adaptive_answer import AnswerEnvelope, AnswerStatus
from core.text_utils import fold_seen_lookalikes
from core.text_utils import MC_VIRAMA_GLYPHS
from core.text_utils import safe_type_name, word_token_spans

_MAX_CLAIMS = 50
_SNIPPET_CHARS = 300

_QUOTED = re.compile(
    r"«([^»]{2,200})»|\"([^\"]{2,200})\"|“([^”]{2,200})”|„([^“]{2,200})“")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# A textual date is one exact claim, in the order stated: extracting
# its numbers separately let "2026 декабря 1" confirm on evidence
# stating "1 декабря 2026", because each number anchored on the month
# word independently (Duet stress residual). The swapped order is
# extracted too, as its own phrase, so it must appear as stated.
_MONTH_WORDS = (
    "января|февраля|марта|апреля|мая|июня|июля|августа|сентября|"
    "октября|ноября|декабря|январь|февраль|март|апрель|май|июнь|"
    "июль|август|сентябрь|октябрь|ноябрь|декабрь|january|february|"
    "march|april|may|june|july|august|september|october|november|"
    "december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
_TEXTUAL_DATES = (
    re.compile(rf"(?<!\w)\d{{1,2}}\s+(?:{_MONTH_WORDS})\s+\d{{4}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)\d{{4}}\s+(?:{_MONTH_WORDS})\s+\d{{1,2}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)(?:{_MONTH_WORDS})\s+\d{{1,2}},?\s+\d{{4}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)\d{{1,2}}\s+(?:{_MONTH_WORDS})(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)(?:{_MONTH_WORDS})\s+\d{{1,2}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)(?:{_MONTH_WORDS})\s+\d{{4}}(?!\w)",
               re.IGNORECASE),
    re.compile(rf"(?<!\w)\d{{4}}\s+(?:{_MONTH_WORDS})(?!\w)",
               re.IGNORECASE),
)
_IDENTIFIERS = (
    # Hyphenated IDs stay whole: "B-17" is not the number 17, and
    # evidence about B-71 must not support it (BI, 2026-12-15).
    # Multi-segment IDs stay whole too: "ZX-41-B" truncated to "ZX-41"
    # let a ZX-41-C ticket confirm on ZX-41-B evidence (BJ/BM,
    # 2026-12-15). Trailing segments are uppercase/digit (or a short
    # lowercase tag) so "B-17-готов" does not swallow the next word.
    re.compile(r"(?<![\w-])[A-Za-zА-ЯЁа-яё]{1,8}-\d+"
               r"(?:-[A-ZА-ЯЁ0-9]{1,8}|-[a-zäöüßа-яё]{1,2}(?![\w]))*"
               r"(?![\w])"),                                              # B-17, ZX-41-B
    # Dotted/slash IDs stay whole too: "A.B.C.D" / "A/B/C" extracted
    # no claim at all, so a neighbouring true number confirmed an
    # invented ID (BO, 2026-12-15). Segments are short and uppercase
    # so ordinary prose ("и/или", "e.g. далее") is not an ID.
    re.compile(r"(?<![\w.])[A-ZА-ЯЁ]{1,4}(?:\.[A-ZА-ЯЁ0-9]{1,4}){2,}"
               r"(?![\w])(?!\.[A-ZА-ЯЁ0-9])"),                           # A.B.C.D
    re.compile(r"(?<![\w/])[A-ZА-ЯЁ]{1,4}(?:/[A-ZА-ЯЁ0-9]{1,4}){2,}"
               r"(?![\w/])"),                                            # A/B/C
)
# Compound claims, most specific first; matched spans are masked so their
# components are never re-extracted as separate, weaker claims.
_COMPOUND = (
    re.compile(r"(?<![\w.,])\d{1,2}\.\d{1,2}\.\d{2,4}(?![\w])(?!\.\d)"),  # 15.12.2026
    re.compile(r"(?<![\w.,:])\d{1,2}:\d{2}(?::\d{2})?(?![\w:])"),          # 12:30[:45]
    *_IDENTIFIERS,
    # A range keeps its whole span whatever dash joins it: "10 — 20"
    # split into bare 10 and 20, which "10-20" evidence states as
    # neither, so even the same range abstained (Codex, 2026-12-15).
    re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?[^\S\r\n]*[-–—][^\S\r\n]*"
               r"\d+(?:[.,]\d+)?(?![\w])"),                              # 10-20
    re.compile(r"(?<![\w.,/])\d+/\d+(?![\w/])"),                           # 1/2
    # Scientific notation is one quantity: "2e9" extracted no claim
    # at all, so it rode on a neighbouring true number and confirmed
    # "3e9" evidence (2026-12-16).
    re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?[eE][+-]?\d+(?![\w])"),       # 2e9
    # Versions/IPs stay whole: "2.5.1" truncated to "2.5" abstained
    # even on verbatim evidence (BO, 2026-12-15).
    re.compile(r"(?<![\w.,])\d+(?:\.\d+){2,}(?![\w])(?!\.\d)"),        # 2.5.1
    # A number glued to a word suffix is an ordinal/adjective, not the
    # bare count: "5-летний" is not supported by "на 5 лет", "3-е
    # место" not by "3 места" (Claude Duet, 2026-12-15).
    # An English ordinal is an exact claim too: "the 1st of 10"
    # extracted only bare 10, so it confirmed "the 2nd of 10"
    # evidence in every layer (2026-12-16).
    re.compile(r"(?<![\w.,])\d+(?i:st|nd|rd|th)(?![\w-])"),              # 1st
    re.compile(r"(?<![\w.,])\d+-[A-Za-zА-ЯЁа-яё]{1,12}(?![\w-])"),        # 5-летний
)
# Sign is part of the claim when attached to the digits ("-5", "−5", "+5");
# a spaced minus is subtraction punctuation, not a sign.
_NUMBER = re.compile(r"(?<![\w.,])[-−+]?\d+(?:[.,]\d+)?\s?%?(?![\w])")
_ENUMERATION = re.compile(r"^\s*\d+[.)]\s")
# Numeric glyphs that are not decimal digits state an exact quantity
# too: "доля ½", "10²", "глава Ⅻ", "H₂O" extracted no claim at all,
# so the invented fraction/exponent/chapter rode on a neighbouring
# true number into CONFIRMED (2026-12-15). The whole glued token is
# the claim, checked verbatim like a quote.
# Anchored to a token start: unanchored, the greedy \w* retried at
# every position inside a 100k-digit run (quadratic backtracking), so
# the huge-digit abstention hung for minutes (2026-12-16).
_NUMERIC_GLYPH = re.compile(
    r"(?<!\w)\w*[\u00b2\u00b3\u00b9\u00bc-\u00be\u2070-\u2079\u2080-\u2089"
    r"\u2150-\u215f\u2160-\u2188\u2189\u2460-\u249b\u24ea]\w*")
_NUMERIC_CLAIM = re.compile(
    r"^[-+]?\d+(?:\.\d+)?e[+-]?\d+$"
    r"|[-+]\d[\d.,:/%-]*$|^\d[\d.,:/%-]*$"
    r"|^[a-zäöüßа-яё]{1,8}-\d+(?:-[a-zäöüßа-яё0-9]{1,8})*$"
    r"|^[a-zäöüßа-яё]{1,4}(?:[./][a-zäöüßа-яё0-9]{1,4}){2,}$"
    r"|^\d+(?:st|nd|rd|th)$"
    r"|^\d+-[a-zäöüßа-яё]{1,12}$")
# Word-or-number tokens of normalised text, for anchor windows.
_TOKEN = re.compile(
    r"[a-zäöüßа-яё]{1,8}-\d+(?:-[a-zäöüßа-яё0-9]{1,8})*(?![\w])"
    r"|[a-zäöüßа-яё]{1,4}(?:[./][a-zäöüßа-яё0-9]{1,4}){2,}(?![\w])|[a-zäöüßа-яё]+"
    r"|(?<![\w.,:/+\-])\d+(?:st|nd|rd|th)(?![\w-])"
    r"|(?<![\w.,:/+\-])\d+-[a-zäöüßа-яё]{1,12}(?![\w-])"
    r"|[$€£¥₽₴₸]"
    r"|(?<![\w.,:/+\-])[-+]?\d+(?:\.\d+)?e[+-]?\d+(?![\w])"
    r"|(?<![\w.,:/+\-])[-+]?\d[\d.,:/-]*\d%?(?![\w%])"
    r"|(?<![\w.,:/+\-])[-+]?\d%?(?![\w%])")
_WORD = re.compile(r"^[a-zäöüßа-яё]+$")
_WORD_LETTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzäöüß"
    "абвгдежзийклмнопрстуфхцчшщъыьэюяё")
_WORD_FRAG = re.compile(r"[a-zäöüßа-яё]+")


def _is_exotic_token(token: str) -> bool:
    """A whole word the [a-zäöüßа-яё] tokeniser cannot see.

    Hindi/Bengali/CJK (and Greek/Armenian/…) subjects vanished from
    every anchor list, so "भाषा has 100 users" confirmed on "Beta
    has 100 users" and a swapped 北京/上海 subject confirmed too —
    the literal layer dropped the subject and checked the bare
    number with its Latin neighbours (probe 2026-12-16; derivation
    already guarded its inheritance path, this is the base layer).
    """
    return bool(token) and not _WORD.match(token) and all(
        unicodedata.category(ch)[0] in "LM" for ch in token)


def _tokenize(text: str) -> list[str]:
    """_TOKEN tokens plus whole exotic-script words, in text order.

    Same rule as derivation's exotic anchors: a word with a >=3-letter
    visible fragment (café -> caf, résumé -> sum) keeps the
    established accent-fold behaviour and is not re-anchored whole;
    Київ (ки+в) and naïve (na+ve) are.  ASCII/Russian/German text
    takes the plain _TOKEN path unchanged.
    """
    if text.isascii() or not any(
            (ch.isalpha() and ch not in _WORD_LETTERS)
            or unicodedata.category(ch) in ("Mn", "Mc")
            for ch in set(text)):
        return _TOKEN.findall(text)
    merged = [(match.start(), 0, match.group())
              for match in _TOKEN.finditer(text)]
    for token, start, _end in word_token_spans(
            text, include_digits=False):
        if _WORD.fullmatch(token):
            continue
        frags = _WORD_FRAG.findall(token)
        if frags and max(len(frag) for frag in frags) >= 3:
            continue
        if len(token) < 2 and unicodedata.category(token[0]) != "Lo":
            continue
        merged.append((start, 1, token))
    merged.sort(key=lambda item: (item[0], item[1]))
    return [token for _start, _kind, token in merged]


_IDENTIFIER = re.compile(r"(?<![\w])[A-Za-z_][A-Za-z0-9_]*(?![\w])")
_ASSIGNED = re.compile(r"(?<![\w])([A-Za-z_][A-Za-z0-9_]*)\s*[:=]\s*[-+]?\d")
_ID_TOKEN = re.compile(r"[a-zäöüßа-яё]{1,8}-\d+(?:-[a-zäöüßа-яё0-9]{1,8})*$")
# A unit or currency next to a number is part of the claim: "12 кг" is
# not "12 г", "$12" is not "€12", "12 мс" is not "12 с". Short units
# (one/two letters, "г", "с" are even grammar letters) were invisible
# to the anchor check and confirmed the wrong quantity (Claude Duet,
# 2026-12-15). Longer unit words ("минут", "рублей") stay anchors.
_CURRENCY = frozenset("$€£¥₽₴₸")
_UNITS = frozenset(
    "км м см мм нм кг г мг мкг т л мл с сек мс мкс нс мин ч д дн нед мес "
    "гб мб кб тб пб бит байт гц кгц мгц ггц вт квт мвт втч квтч в ма а "
    "руб р коп грн тг млн млрд трлн шт "
    "km m cm mm nm kg g mg t l ml s sec ms us ns min h hr d wk mo yr "
    "gb mb kb tb pb b hz khz mhz ghz w kw mw kwh v ma usd eur rub "
    "pcs bn mn k ft in yd mi mph kbps mbps gbps tbps "
    "kbit mbit gbit tbit kbitps mbitps gbitps tbitps".split())
# Full-word units/currencies canonicalised (Duet stress corpus):
# "12 недель" is not "12 месяцев", "500 долларов" is not "500 евро",
# while "12 дней" and "12 days" agree.
_UNIT_GROUPS = {
    "day": "д дн день дня дней сутки суток d day days",
    "week": "нед неделя недели недель неделю wk week weeks",
    "month": "мес месяц месяца месяцев mo month months",
    "year": "год года лет yr year years",
    "hour": "ч час часа часов h hr hour hours",
    "minute": "мин минута минуты минут min minute minutes",
    "second": "с сек секунда секунды секунд s sec second seconds",
    "degree": "градус градуса градусов degree degrees",
    "person": "человек чел person persons people",
    "rub": "₽ руб р рубль рубля рублей rub rubles roubles",
    "usd": "$ доллар доллара долларов usd dollar dollars",
    "eur": "€ евро eur euro euros",
    "gbp": "£ фунт фунта фунтов gbp pound pounds",
    "km": "км километр километра километров km kilometer kilometers kilometre kilometres",
    "m": "м метр метра метров m meter meters metre metres",
    "kg": "кг килограмм килограмма килограммов kg kilogram kilograms",
    "g": "г грамм грамма граммов g gram grams",
    "t": "т тонна тонны тонн t ton tons tonne tonnes",
    "mile": "миля мили миль mile miles",
    "foot": "фут фута футов foot feet",
    "gb": "гб gb", "mb": "мб mb", "tb": "тб tb", "kb": "кб kb",
}
_UNIT_CANON = {word: canon for canon, words in _UNIT_GROUPS.items()
               for word in words.split()}
# Generic neighbours anchor nothing: "всего 12" in any evidence would
# otherwise carry any "всего 12 ответов" answer.
_STOPWORDS = frozenset(
    "всего итого примерно около почти ровно точно также тоже это что как "
    "для при или уже ещё еще был была были есть нет вот так там тут "
    "когда после перед более менее очень можно нужно будет была быть сейчас "
    "теперь сегодня завтра вчера "
    "total about around exactly also this that with from there then than "
    "the a an currently now today tomorrow yesterday "
    "more less very just".split())
_NEGATIONS = frozenset(
    "не нет нету нельзя никогда ни без not never no cannot without "
    "nicht kein keine keinen niemals keineswegs keinesfalls ohne".split())
# Qualifier words flip or soften the stated fact; see _qualifiers.
_HYPOTHETICAL = frozenset("если бы if would".split())
# will/будет is future, planned/expected is plan: one shared label
# strengthened "the planned owner" evidence into a "will be" claim
# and plain claims confirmed on expected/intends/scheduled/plans-to
# evidence (2026-12-16).  "plans to"/"set to" are phrase labels in
# _sentence_labels; indicative is its own qualifier, not plain.
_PLAN_WORDS = frozenset(
    "plan planned planning expected expects scheduled intends intend "
    "intended".split())
_FUTURE_WORDS = frozenset("будет будут will".split())
_INDICATIVE_WORDS = frozenset("indicative".split())
_PLAN_PREFIXES = ("планиру", "запланир", "намерен", "предсто", "ожида")
_POSSIBLE_WORDS = frozenset(
    "наверное кажется может maybe perhaps possibly probably might".split())
_POSSIBLE_PREFIXES = ("возможн", "вероятн")
_OUTDATED = frozenset("раньше ранее прежде formerly previously".split())
# Evidential hedges report a claim without stating it: "reportedly /
# allegedly / якобы 450" and "unconfirmed 450" confirmed a plain "450"
# (2026-12-16) while rumour/denial words already negated.  Attribution
# verbs (said/claimed/believed, говорят/считается) are the same axis:
# somebody saying it is provenance, not the fact itself.  Past copula
# (was/were, был/было) states a former state, not the present one the
# plain claim asserts; the same marker on both sides still confirms.
_REPORTED = frozenset(
    "reportedly allegedly supposedly apparently seemingly ostensibly "
    "purportedly reputedly unconfirmed unverified angeblich vermutlich "
    "якобы предположительно говорят считается сообщениям слухам".split())
_REPORTED_VERBS = frozenset("said claimed believed thought".split())
_PAST_COPULA = frozenset("was were had war waren был была было были".split())
_QUALIFIER_WORDS = {
    **{word: "neg" for word in _NEGATIONS},
    **{word: "hypothetical" for word in _HYPOTHETICAL},
    **{word: "plan" for word in _PLAN_WORDS},
    **{word: "future" for word in _FUTURE_WORDS},
    **{word: "indicative" for word in _INDICATIVE_WORDS},
    **{word: "possible" for word in _POSSIBLE_WORDS},
    **{word: "outdated" for word in _OUTDATED},
    **{word: "reported" for word in _REPORTED},
    **{word: "reported" for word in _REPORTED_VERBS},
    **{word: "outdated" for word in _PAST_COPULA},
}
_OUTDATED_PREFIXES = ("устарел", "отмен", "superseded", "obsolete", "outdated",
                      "removed", "deprecated", "legacy")
# Denial/rumour negates a reported claim (Duet stress corpus).
_DENIAL_PREFIXES = ("опроверг", "отрица", "неправд", "неверн", "слух",
                    "ложь", "ложн", "denied", "denies", "deny", "rumo",
                    "untrue", "false")
# Bounds keep their direction: "больше 450" is not "меньше 450".
# Same vocabulary as the derivation layer: "below"/"above"/"ниже"/
# "выше" bounded a quantity there but confirmed a plain claim here
# (2026-12-16).
_BOUNDS = {
    "больше": "gt", "более": "gt", "свыше": "gt", "выше": "gt",
    "more": "gt", "over": "gt", "above": "gt",
    "меньше": "lt", "менее": "lt", "ниже": "lt",
    "less": "lt", "under": "lt", "below": "lt",
    "около": "approx", "примерно": "approx", "почти": "approx",
    "about": "approx", "around": "approx", "nearly": "approx",
    "минимум": "min", "максимум": "max",
    # Second wave (2026-12-16): "fewer than 450", "in excess of 450",
    # "shy of 450", "circa 450", "max. of 450", "exceeding 450",
    # "beneath 450", "upwards/downwards of 450" all confirmed a plain
    # "450" claim -- the bound word was simply missing here while its
    # synonyms ("less", "more", "about", "maximum") already bounded.
    "fewer": "lt", "beneath": "lt", "shy": "lt", "downwards": "lt",
    "exceeding": "gt", "exceeds": "gt", "exceed": "gt",
    "surpassing": "gt", "surpasses": "gt", "upwards": "gt",
    "excess": "gt",
    "circa": "approx", "approx": "approx", "approximately": "approx",
    "roughly": "approx", "порядка": "approx", "ca": "approx",
    "ок": "approx",
    "max": "max", "maximum": "max", "min": "min", "minimum": "min",
    "макс": "max", "мин": "min",
    "превышает": "gt", "превышают": "gt", "превысил": "gt",
    "превысила": "gt",
    # Third wave (2026-12-16): "в пределах 450" / "within 450" is an
    # up-to bound, not the exact quantity.
    "пределах": "max", "within": "max",
    # German bounds the derivation layer already bounds: plain
    # "höchstens/mindestens/ungefähr 450" confirmed a plain exact
    # claim here (probe 2026-12-16), Mn-split or not.
    "höchstens": "max", "maximal": "max", "capped": "max",
    "mindestens": "min", "minimal": "min",
    "ungefähr": "approx", "etwa": "approx",
}
# Direction/antonym axes flip meaning while every digit stays put:
# tier-1 verifier closed this, answer/derivation lagged -- "price fell
# to 100" confirmed on "price rose to 100", "10 shops are open" on
# "closed", "tomorrow" on "yesterday", "must pay 10" on "may",
# "все 10" on "некоторые 10", "5 percent" on "5 percentage points"
# (2026-12-16). Each pole is a qualifier label (same vocabulary as
# core/verifier.py, plus quantifier and percent/points axes): a flip,
# an invented direction or a dropped one mismatches the signature and
# abstains; synonyms share a pole, so honest rewording still confirms.
_DIRECTION_WORDS = {
    **{w: "dir:up" for w in (
        "rose", "rise", "rises", "risen", "rising", "increased",
        "increase", "increases", "grew", "grow", "grows", "growth",
        "вырос", "выросла", "выросли", "выросло", "рост", "роста",
        "увеличился", "увеличилась", "увеличились", "увеличилось",
        "увеличение", "повысился", "повысилась", "поднялся",
        "поднялась")},
    **{w: "dir:down" for w in (
        "fell", "fall", "falls", "fallen", "falling", "decreased",
        "decrease", "decreases", "declined", "decline", "dropped",
        "drop", "упал", "упала", "упали", "упало", "падение",
        "падения", "снизился", "снизилась", "снизились", "снижение",
        "уменьшился", "уменьшилась", "уменьшились", "опустился",
        "опустилась")},
    **{w: "dir:north" for w in (
        "north", "northern", "север", "севера", "севере", "севернее",
        "северный", "северная", "северное")},
    **{w: "dir:south" for w in (
        "south", "southern", "юг", "юга", "юге", "южнее", "южный",
        "южная", "южное")},
    **{w: "dir:east" for w in (
        "east", "eastern", "восток", "востока", "востоке",
        "восточнее", "восточный", "восточная")},
    **{w: "dir:west" for w in (
        "west", "western", "запад", "запада", "западе", "западнее",
        "западный", "западная")},
    **{w: "dir:left" for w in (
        "left", "слева", "левый", "левая", "левое", "налево")},
    **{w: "dir:right" for w in (
        "right", "справа", "правый", "правая", "правое", "направо")},
    **{w: "dir:above" for w in ("above", "выше")},
    **{w: "dir:below" for w in ("below", "ниже")},
    **{w: "dir:buy" for w in (
        "bought", "buy", "buys", "купил", "купила", "купили",
        "покупает", "покупка", "покупки")},
    **{w: "dir:sell" for w in (
        "sold", "sell", "sells", "продал", "продала", "продали",
        "продает", "продажа", "продажи")},
    **{w: "dir:open" for w in (
        "open", "opened", "открыт", "открыта", "открыты", "открыто",
        "открыл", "открыла")},
    **{w: "dir:closed" for w in (
        "closed", "close", "закрыт", "закрыта", "закрыты", "закрыто",
        "закрыл", "закрыла")},
    **{w: "dir:first" for w in (
        "first", "первый", "первая", "первое", "первым", "первой")},
    **{w: "dir:last" for w in (
        "last", "последний", "последняя", "последнее", "последним",
        "последней")},
    **{w: "dir:tomorrow" for w in ("tomorrow", "завтра")},
    **{w: "dir:yesterday" for w in ("yesterday", "вчера")},
    **{w: "dir:half" for w in ("half", "половина", "половины")},
    **{w: "dir:double" for w in (
        "double", "doubled", "twice", "дважды", "вдвое")},
    **{w: "dir:older" for w in ("older", "старше", "старший", "старшая")},
    **{w: "dir:younger" for w in (
        "younger", "младше", "младший", "младшая")},
    **{w: "dir:inside" for w in ("inside", "внутри")},
    **{w: "dir:outside" for w in ("outside", "снаружи")},
    **{w: "dir:must" for w in (
        "must", "shall", "должен", "должна", "должны", "обязан",
        "обязана", "обязаны")},
    **{w: "dir:may" for w in ("may", "можно", "разрешено", "разрешена")},
    # Second-wave axes (2026-12-16): before/after, permission,
    # obligation, inclusion, pass/fail, presence, early/late,
    # added/removed and alive/dead flipped just as silently.
    # Allowed shares the may pole and required the must pole, so
    # honest synonyms confirm; the opposite poles are their own.
    **{w: "dir:must" for w in (
        "required", "mandatory", "обязательно", "обязателен",
        "обязательна", "обязательны")},
    **{w: "dir:may" for w in (
        "allowed", "permitted", "допустимо", "разрешен")},
    **{w: "dir:before" for w in ("before",)},
    **{w: "dir:after" for w in ("after", "после")},
    **{w: "dir:forbidden" for w in (
        "forbidden", "prohibited", "banned", "запрещено",
        "запрещена", "запрещен", "запрещены")},
    **{w: "dir:optional" for w in (
        "optional", "необязательно", "необязателен",
        "необязательна", "необязательны")},
    **{w: "dir:included" for w in (
        "included", "includes", "включено", "включена", "включен",
        "включены")},
    **{w: "dir:excluded" for w in (
        "excluded", "excludes", "исключено", "исключена",
        "исключен", "исключены")},
    **{w: "dir:passed" for w in (
        "passed", "pass", "сдан", "сдана", "сданы", "пройден",
        "пройдена")},
    **{w: "dir:failed" for w in (
        "failed", "fail", "провален", "провалена", "провалены",
        "провалил", "провалила")},
    **{w: "dir:present" for w in (
        "present", "присутствует", "присутствуют",
        "присутствовал", "присутствовала")},
    **{w: "dir:absent" for w in (
        "absent", "отсутствует", "отсутствуют", "отсутствовал",
        "отсутствовала")},
    **{w: "dir:early" for w in ("early", "рано")},
    **{w: "dir:late" for w in ("late", "поздно")},
    **{w: "dir:added" for w in (
        "added", "добавлен", "добавлена", "добавлено",
        "добавлены")},
    **{w: "dir:removed" for w in (
        "removed", "удален", "удалена", "удалено", "удалены")},
    **{w: "dir:alive" for w in ("alive", "жив", "жива", "живы")},
    **{w: "dir:dead" for w in (
        "dead", "мертв", "мертва", "мертвы", "погиб", "погибла")},
    # Third-wave axes (2026-12-16): everywhere/nowhere, win/lose,
    # accept/reject, valid/invalid, available/unavailable,
    # online/offline, active/inactive, legal/illegal,
    # guilty/innocent, sent/received, entered/exited,
    # started/finished, gave/took, arrived/departed,
    # income/expense, profit/loss and the quantifier poles
    # everyone/everything/both vs nobody/nothing/neither flipped
    # just as silently (tier-1 lacked the quantifier poles too).
    **{w: "dir:everywhere" for w in ("everywhere", "везде", "повсюду")},
    **{w: "dir:nowhere" for w in ("nowhere", "нигде")},
    **{w: "dir:won" for w in (
        "won", "win", "wins", "winning", "victory",
        "выиграл", "выиграла", "выиграли", "выиграло", "победа",
        "победы", "победил", "победила", "победили")},
    **{w: "dir:lost" for w in (
        "lost", "lose", "loses", "losing", "defeat",
        "проиграл", "проиграла", "проиграли", "проиграло",
        "поражение", "поражения")},
    **{w: "dir:accepted" for w in (
        "accepted", "accept", "accepts",
        "принято", "принят", "принята", "приняты")},
    **{w: "dir:rejected" for w in (
        "rejected", "reject", "rejects",
        "отклонено", "отклонен", "отклонена", "отклонены")},
    **{w: "dir:valid" for w in (
        "valid", "действителен", "действительна", "действительны")},
    **{w: "dir:invalid" for w in (
        "invalid", "недействителен", "недействительна",
        "недействительны")},
    **{w: "dir:available" for w in (
        "available", "доступен", "доступна", "доступны", "доступно")},
    **{w: "dir:unavailable" for w in (
        "unavailable", "недоступен", "недоступна", "недоступны",
        "недоступно")},
    **{w: "dir:online" for w in ("online", "онлайн")},
    **{w: "dir:offline" for w in ("offline", "офлайн", "оффлайн")},
    **{w: "dir:active" for w in (
        "active", "активен", "активна", "активны")},
    **{w: "dir:inactive" for w in (
        "inactive", "неактивен", "неактивна", "неактивны")},
    **{w: "dir:legal" for w in (
        "legal", "законно", "законен", "законна", "законны")},
    **{w: "dir:illegal" for w in (
        "illegal", "незаконно", "незаконен", "незаконна",
        "незаконны")},
    **{w: "dir:guilty" for w in (
        "guilty", "виновен", "виновна", "виновны")},
    **{w: "dir:innocent" for w in (
        "innocent", "невиновен", "невиновна", "невиновны")},
    **{w: "dir:sent" for w in (
        "sent", "send", "sends",
        "отправлено", "отправлен", "отправлена", "отправлены")},
    **{w: "dir:received" for w in (
        "received", "receive", "receives",
        "получено", "получен", "получена", "получены")},
    **{w: "dir:entered" for w in (
        "entered", "enter", "enters",
        "вошел", "вошла", "вошли", "вошло")},
    **{w: "dir:exited" for w in (
        "exited", "exit", "exits",
        "вышел", "вышла", "вышли", "вышло")},
    **{w: "dir:started" for w in (
        "started", "began", "begin", "begins",
        "начался", "началась", "началось", "начались")},
    **{w: "dir:finished" for w in (
        "finished", "ended",
        "закончился", "закончилась", "закончилось", "закончились",
        "завершился", "завершилась", "завершились")},
    **{w: "dir:gave" for w in (
        "gave", "give", "gives", "дал", "дала", "дали", "дало")},
    **{w: "dir:took" for w in (
        "took", "take", "takes", "взял", "взяла", "взяли", "взяло")},
    **{w: "dir:arrived" for w in (
        "arrived", "arrive", "arrives",
        "прибыл", "прибыла", "прибыли", "прибыло")},
    **{w: "dir:departed" for w in (
        "departed", "depart", "departs",
        "уехал", "уехала", "уехали", "уехало",
        "отбыл", "отбыла", "отбыли")},
    **{w: "dir:income" for w in (
        "income", "доход", "дохода", "доходы", "доходов")},
    **{w: "dir:expense" for w in (
        "expense", "expenses", "расход", "расхода", "расходы",
        "расходов")},
    **{w: "dir:profit" for w in (
        "profit", "profits", "прибыль", "прибыли")},
    **{w: "dir:loss" for w in (
        "loss", "losses", "убыток", "убытка", "убытки", "убытков")},
    **{w: "quant:all" for w in (
        "everyone", "everybody", "everything")},
    **{w: "quant:none" for w in (
        "nobody", "noone", "nothing", "neither",
        "никто", "никого", "ничто", "ничего")},
    **{w: "quant:both" for w in ("both", "оба", "обе", "обоих")},
    **{w: "quant:all" for w in (
        "all", "every", "each", "все", "всё", "всех", "каждый",
        "каждая", "каждое")},
    **{w: "quant:some" for w in (
        "some", "several", "некоторые", "некоторых", "несколько",
        "нескольких")},
    **{w: "unit:percent" for w in (
        "percent", "процент", "процента", "процентов", "проценте")},
    **{w: "unit:pct_points" for w in (
        "percentage", "points", "процентных", "процентный",
        "процентного", "пунктов", "пункта", "пункты")},
    # Fourth-wave axes (2026-12-16): public/private, visible/hidden,
    # known/unknown, safe/dangerous, correct/wrong,
    # possible/impossible, permanent/temporary, local/remote,
    # domestic/foreign, internal/external, upper/lower,
    # import/export, hired/fired, promoted/demoted,
    # supported/opposed, positive/negative, paid/unpaid,
    # published/unpublished, signed/unsigned, complete/incomplete,
    # full/empty, asleep/awake, employed/unemployed,
    # morning/evening, summer/winter, maximum/minimum,
    # borrowed/lent, deposited/withdrew, locked/unlocked,
    # connected/disconnected and enabled/disabled flipped just as
    # silently in every layer (71/101 probed cases CONFIRMED).
    # always/never, true/false, approved/denied already abstain
    # through the negation layer and are not duplicated.
    **{w: "dir:public" for w in (
        "public", "публичный", "публичная", "публичные", "публичны",
        "публично")},
    **{w: "dir:private" for w in (
        "private", "privately", "частный", "частная", "частные",
        "частны")},
    **{w: "dir:visible" for w in (
        "visible", "видимый", "видимая", "видимые", "видимы",
        "видима")},
    **{w: "dir:hidden" for w in (
        "hidden", "invisible", "скрытый", "скрытая", "скрытые",
        "скрыты", "скрыто", "невидимый", "невидимая", "невидимые",
        "невидимы")},
    **{w: "dir:known" for w in (
        "known", "известен", "известна", "известны", "известный",
        "известная", "известные")},
    **{w: "dir:unknown" for w in (
        "unknown", "неизвестен", "неизвестна", "неизвестны",
        "неизвестный", "неизвестная", "неизвестные")},
    **{w: "dir:safe" for w in (
        "safe", "безопасный", "безопасная", "безопасные",
        "безопасны", "безопасно")},
    **{w: "dir:dangerous" for w in (
        "dangerous", "опасный", "опасная", "опасные", "опасны",
        "опасно")},
    **{w: "dir:correct" for w in (
        "correct", "верен", "верна", "верны", "верно", "верный",
        "верная", "верные")},
    **{w: "dir:wrong" for w in (
        "wrong", "incorrect", "неверен", "неверна", "неверны",
        "неверно", "неверный", "неверная", "неверные")},
    **{w: "dir:possible" for w in (
        "possible", "возможно", "возможный", "возможная",
        "возможные", "возможен", "возможна", "возможны")},
    **{w: "dir:impossible" for w in (
        "impossible", "невозможно", "невозможный", "невозможная",
        "невозможные", "невозможен", "невозможна", "невозможны")},
    **{w: "dir:permanent" for w in (
        "permanent", "permanently", "постоянный", "постоянная",
        "постоянные", "постоянны", "постоянно")},
    **{w: "dir:temporary" for w in (
        "temporary", "temporarily", "временный", "временная",
        "временные", "временны", "временно")},
    **{w: "dir:local" for w in (
        "local", "locally", "местный", "местная", "местные",
        "локальный", "локальная", "локальные", "локально")},
    **{w: "dir:remote" for w in (
        "remote", "remotely", "дистанционный", "дистанционная",
        "дистанционные", "дистанционно")},
    **{w: "dir:domestic" for w in (
        "domestic", "отечественный", "отечественная",
        "отечественные")},
    **{w: "dir:foreign" for w in (
        "foreign", "иностранный", "иностранная", "иностранные",
        "зарубежный", "зарубежная", "зарубежные")},
    **{w: "dir:internal" for w in (
        "internal", "internally", "внутренний", "внутренняя",
        "внутренние", "внутренне")},
    **{w: "dir:external" for w in (
        "external", "externally", "внешний", "внешняя", "внешние",
        "внешне")},
    **{w: "dir:upper" for w in (
        "upper", "верхний", "верхняя", "верхние")},
    **{w: "dir:lower" for w in (
        "lower", "нижний", "нижняя", "нижние")},
    **{w: "dir:import" for w in (
        "import", "imports", "imported", "импорт", "импорта",
        "импорты")},
    **{w: "dir:export" for w in (
        "export", "exports", "exported", "экспорт", "экспорта",
        "экспорты")},
    **{w: "dir:hired" for w in (
        "hired", "hire", "hires", "нанят", "нанята", "наняты",
        "нанято")},
    **{w: "dir:fired" for w in (
        "fired", "fire", "fires", "уволен", "уволена", "уволены",
        "уволено")},
    **{w: "dir:promoted" for w in ("promoted", "promote", "promotes")},
    **{w: "dir:demoted" for w in ("demoted", "demote", "demotes")},
    **{w: "dir:supported" for w in (
        "supported", "support", "supports", "поддержан",
        "поддержана", "поддержаны", "поддержано")},
    **{w: "dir:opposed" for w in ("opposed", "oppose", "opposes")},
    **{w: "dir:positive" for w in (
        "positive", "положительный", "положительная",
        "положительные", "положителен", "положительна",
        "положительны", "положительно")},
    **{w: "dir:negative" for w in (
        "negative", "отрицательный", "отрицательная",
        "отрицательные", "отрицателен", "отрицательна",
        "отрицательны", "отрицательно")},
    **{w: "dir:paid" for w in (
        "paid", "оплачен", "оплачена", "оплачены", "оплачено")},
    **{w: "dir:unpaid" for w in (
        "unpaid", "неоплачен", "неоплачена", "неоплачены",
        "неоплачено")},
    **{w: "dir:published" for w in (
        "published", "publish", "publishes", "опубликован",
        "опубликована", "опубликованы", "опубликовано")},
    **{w: "dir:unpublished" for w in (
        "unpublished", "неопубликован", "неопубликована",
        "неопубликованы", "неопубликовано")},
    **{w: "dir:signed" for w in (
        "signed", "подписан", "подписана", "подписаны",
        "подписано")},
    **{w: "dir:unsigned" for w in (
        "unsigned", "неподписан", "неподписана", "неподписаны",
        "неподписано")},
    **{w: "dir:complete" for w in (
        "complete", "completed", "завершен", "завершена",
        "завершены", "завершено")},
    **{w: "dir:incomplete" for w in (
        "incomplete", "незавершен", "незавершена", "незавершены",
        "незавершено")},
    **{w: "dir:full" for w in (
        "full", "заполнен", "заполнена", "заполнены", "заполнено")},
    **{w: "dir:empty" for w in (
        "empty", "пуст", "пуста", "пусты", "пусто", "пустой",
        "пустая", "пустые")},
    **{w: "dir:asleep" for w in ("asleep", "спит", "спят")},
    **{w: "dir:awake" for w in (
        "awake", "бодрствует", "бодрствуют")},
    **{w: "dir:employed" for w in (
        "employed", "трудоустроен", "трудоустроена",
        "трудоустроены")},
    **{w: "dir:unemployed" for w in (
        "unemployed", "безработный", "безработная", "безработные",
        "безработен", "безработна", "безработны")},
    **{w: "dir:morning" for w in ("morning", "утро", "утром")},
    **{w: "dir:evening" for w in ("evening", "вечер", "вечером")},
    **{w: "dir:summer" for w in ("summer", "лето", "летом")},
    **{w: "dir:winter" for w in ("winter", "зима", "зимой")},
    **{w: "dir:maximum" for w in (
        "maximum", "максимум", "максимальный", "максимальная",
        "максимальные")},
    **{w: "dir:minimum" for w in (
        "minimum", "минимум", "минимальный", "минимальная",
        "минимальные")},
    **{w: "dir:borrowed" for w in ("borrowed", "borrow", "borrows")},
    **{w: "dir:lent" for w in ("lent", "lend", "lends")},
    **{w: "dir:deposited" for w in (
        "deposited", "deposit", "deposits")},
    **{w: "dir:withdrew" for w in (
        "withdrew", "withdraw", "withdraws", "withdrawn")},
    **{w: "dir:locked" for w in (
        "locked", "заблокирован", "заблокирована",
        "заблокированы", "заблокировано")},
    **{w: "dir:unlocked" for w in (
        "unlocked", "разблокирован", "разблокирована",
        "разблокированы", "разблокировано")},
    **{w: "dir:connected" for w in (
        "connected", "подключен", "подключена", "подключены",
        "подключено")},
    **{w: "dir:disconnected" for w in (
        "disconnected", "отключен", "отключена", "отключены",
        "отключено")},
    **{w: "dir:enabled" for w in (
        "enabled", "активирован", "активирована", "активированы",
        "активировано")},
    **{w: "dir:disabled" for w in (
        "disabled", "деактивирован", "деактивирована",
        "деактивированы", "деактивировано")},
    # Fifth-wave axes (2026-12-16): role/gender nouns (men/women,
    # fathers/mothers, teachers/students, doctors/patients,
    # employers/employees, ancestors/descendants, kings/queens)
    # and quality poles (hot/cold, fast/slow, heavy/light,
    # strong/weak, rich/poor, happy/sad, married/single,
    # free/occupied, clean/dirty, wet/dry, hard/soft, loud/quiet,
    # bright/dark, day/night, sick/healthy, new/old,
    # expensive/cheap, easy/difficult, simple/complex,
    # major/minor, senior/junior, big/small, young/old) flipped
    # just as silently (49/49 probed cases CONFIRMED in at least
    # one layer; tier-1 confirmed every noun swap).
    **{w: "dir:men" for w in (
        "men", "man", "мужчин", "мужчины", "мужчина")},
    **{w: "dir:women" for w in (
        "women", "woman", "женщин", "женщины", "женщина")},
    **{w: "dir:fathers" for w in ("fathers", "father", "отцов", "отцы")},
    **{w: "dir:mothers" for w in (
        "mothers", "mother", "матерей", "матери")},
    **{w: "dir:sons" for w in ("sons", "son", "сыновей", "сыновья")},
    **{w: "dir:daughters" for w in (
        "daughters", "daughter", "дочерей", "дочери")},
    **{w: "dir:brothers" for w in (
        "brothers", "brother", "братьев", "братья")},
    **{w: "dir:sisters" for w in (
        "sisters", "sister", "сестер", "сестры")},
    **{w: "dir:husbands" for w in (
        "husbands", "husband", "мужей", "мужья")},
    **{w: "dir:wives" for w in ("wives", "wife", "жен", "жены")},
    **{w: "dir:teachers" for w in (
        "teachers", "teacher", "учителей", "учителя")},
    **{w: "dir:students" for w in (
        "students", "student", "учеников", "ученики",
        "студентов", "студенты")},
    **{w: "dir:doctors" for w in (
        "doctors", "doctor", "врачей", "врачи")},
    **{w: "dir:patients" for w in (
        "patients", "patient", "пациентов", "пациенты")},
    **{w: "dir:employers" for w in (
        "employers", "employer", "работодателей", "работодатели")},
    **{w: "dir:employees" for w in (
        "employees", "employee", "сотрудников", "сотрудники")},
    **{w: "dir:buyers" for w in (
        "buyers", "buyer", "покупателей", "покупатели")},
    **{w: "dir:sellers" for w in (
        "sellers", "seller", "продавцов", "продавцы")},
    **{w: "dir:senders" for w in (
        "senders", "sender", "отправителей", "отправители")},
    **{w: "dir:recipients" for w in (
        "recipients", "recipient", "получателей", "получатели")},
    **{w: "dir:authors" for w in (
        "authors", "author", "авторов", "авторы")},
    **{w: "dir:readers" for w in (
        "readers", "reader", "читателей", "читатели")},
    **{w: "dir:owners" for w in (
        "owners", "owner", "владельцев", "владельцы")},
    **{w: "dir:tenants" for w in (
        "tenants", "tenant", "арендаторов", "арендаторы")},
    **{w: "dir:leaders" for w in (
        "leaders", "leader", "лидеров", "лидеры")},
    **{w: "dir:followers" for w in (
        "followers", "follower", "последователей", "последователи")},
    **{w: "dir:ancestors" for w in (
        "ancestors", "ancestor", "предков", "предки")},
    **{w: "dir:descendants" for w in (
        "descendants", "descendant", "потомков", "потомки")},
    **{w: "dir:kings" for w in ("kings", "king", "королей", "короли")},
    **{w: "dir:queens" for w in (
        "queens", "queen", "королев", "королевы")},
    **{w: "dir:boys" for w in ("boys", "boy", "мальчиков", "мальчики")},
    **{w: "dir:girls" for w in (
        "girls", "girl", "девочек", "девочки")},
    **{w: "dir:male" for w in ("males", "male", "мужской", "мужские")},
    **{w: "dir:female" for w in (
        "females", "female", "женский", "женские")},
    **{w: "dir:parents" for w in (
        "parents", "parent", "родителей", "родители")},
    **{w: "dir:children" for w in (
        "children", "child", "детей", "дети")},
    **{w: "dir:hot" for w in (
        "hot", "горячие", "горячий", "горячая", "горячо")},
    **{w: "dir:cold" for w in (
        "cold", "холодные", "холодный", "холодная", "холодно")},
    **{w: "dir:fast" for w in (
        "fast", "быстрые", "быстрый", "быстрая", "быстро")},
    **{w: "dir:slow" for w in (
        "slow", "медленные", "медленный", "медленная", "медленно")},
    **{w: "dir:heavy" for w in (
        "heavy", "тяжелые", "тяжелый", "тяжелая")},
    **{w: "dir:light" for w in (
        "light", "легкие", "легкий", "легкая")},
    **{w: "dir:strong" for w in (
        "strong", "сильные", "сильный", "сильная")},
    **{w: "dir:weak" for w in (
        "weak", "слабые", "слабый", "слабая")},
    **{w: "dir:rich" for w in (
        "rich", "богатые", "богатый", "богатая")},
    **{w: "dir:poor" for w in (
        "poor", "бедные", "бедный", "бедная")},
    **{w: "dir:happy" for w in (
        "happy", "счастливые", "счастливый", "счастливая")},
    **{w: "dir:sad" for w in (
        "sad", "грустные", "грустный", "грустная")},
    **{w: "dir:married" for w in (
        "married", "женаты", "женат", "замужем")},
    **{w: "dir:single" for w in (
        "single", "холосты", "холост", "холостые")},
    **{w: "dir:free" for w in (
        "free", "свободные", "свободный", "свободная", "свободны")},
    **{w: "dir:occupied" for w in (
        "occupied", "занятые", "занятый", "занятая", "заняты")},
    **{w: "dir:clean" for w in (
        "clean", "чистые", "чистый", "чистая")},
    **{w: "dir:dirty" for w in (
        "dirty", "грязные", "грязный", "грязная")},
    **{w: "dir:wet" for w in (
        "wet", "мокрые", "мокрый", "мокрая")},
    **{w: "dir:dry" for w in (
        "dry", "сухие", "сухой", "сухая")},
    **{w: "dir:hard" for w in (
        "hard", "твердые", "твердый", "твердая")},
    **{w: "dir:soft" for w in (
        "soft", "мягкие", "мягкий", "мягкая")},
    **{w: "dir:loud" for w in (
        "loud", "громкие", "громкий", "громкая", "громко")},
    **{w: "dir:quiet" for w in (
        "quiet", "тихие", "тихий", "тихая", "тихо")},
    **{w: "dir:bright" for w in (
        "bright", "яркие", "яркий", "яркая", "ярко")},
    **{w: "dir:dark" for w in (
        "dark", "темные", "темный", "темная", "темно")},
    **{w: "dir:day" for w in ("day", "день", "днем")},
    **{w: "dir:night" for w in ("night", "ночь", "ночью")},
    **{w: "dir:sick" for w in (
        "sick", "больные", "больной", "больная", "больны")},
    **{w: "dir:healthy" for w in (
        "healthy", "здоровые", "здоровый", "здоровая", "здоровы")},
    **{w: "dir:new" for w in (
        "new", "новые", "новый", "новая", "новое")},
    **{w: "dir:old" for w in (
        "old", "старые", "старый", "старая", "старое")},
    **{w: "dir:expensive" for w in (
        "expensive", "дорогие", "дорогой", "дорогая", "дорого")},
    **{w: "dir:cheap" for w in (
        "cheap", "дешевые", "дешевый", "дешевая", "дешево")},
    **{w: "dir:easy" for w in (
        "easy", "легко")},
    **{w: "dir:difficult" for w in (
        "difficult", "трудные", "трудный", "трудная", "трудно",
        "сложные", "сложный", "сложная", "сложно")},
    **{w: "dir:simple" for w in (
        "simple", "простые", "простой", "простая", "просто")},
    **{w: "dir:complex" for w in ("complex",)},
    **{w: "dir:major" for w in (
        "major", "крупные", "крупный", "крупная")},
    **{w: "dir:minor" for w in (
        "minor", "мелкие", "мелкий", "мелкая")},
    **{w: "dir:senior" for w in ("senior", "старшие")},
    **{w: "dir:junior" for w in ("junior", "младшие")},
    **{w: "dir:big" for w in (
        "big", "большие", "большой", "большая")},
    **{w: "dir:small" for w in (
        "small", "маленькие", "маленький", "маленькая")},
    **{w: "dir:young" for w in (
        "young", "молодые", "молодой", "молодая")},
    # Sixth-wave axes (2026-12-16): frequency and superlative poles
    # flipped silently in every layer ("always" on "sometimes",
    # "earliest/highest/best" on "latest/lowest/worst", RU
    # всегда/иногда, первые/последние, лучшие/худшие; 31/49 probed
    # quantifier/unit cases CONFIRMED in at least one layer).
    # never/никогда already abstain through negation.
    **{w: "dir:always" for w in ("always", "всегда")},
    **{w: "dir:sometimes" for w in ("sometimes", "иногда")},
    **{w: "dir:often" for w in ("often", "часто")},
    **{w: "dir:rarely" for w in ("rarely", "редко")},
    **{w: "dir:earliest" for w in ("earliest",)},
    **{w: "dir:latest" for w in ("latest",)},
    **{w: "dir:highest" for w in ("highest",)},
    **{w: "dir:lowest" for w in ("lowest",)},
    **{w: "dir:best" for w in (
        "best", "лучшие", "лучший", "лучшая", "лучшее", "лучших",
        "лучшим")},
    **{w: "dir:worst" for w in (
        "worst", "худшие", "худший", "худшая", "худшее", "худших",
        "худшим")},
    **{w: "dir:first" for w in ("первые", "первых", "первыми")},
    **{w: "dir:last" for w in ("последние", "последних", "последними")},
    # Unit words are part of the claim (2026-12-16): "10 liters" on
    # "10 gallons" and "10 centimeters" on "10 meters" confirmed
    # because only percent carried a unit label. Canonical label per
    # unit, synonyms share it, so "10 km" on "10 kilometers" still
    # confirms while a swapped or dropped unit abstains.
    **{w: "unit:eur" for w in ("eur", "euro", "euros", "евро")},
    **{w: "unit:usd" for w in (
        "usd", "dollar", "dollars", "доллар", "доллара", "долларов")},
    **{w: "unit:rub" for w in (
        "rub", "ruble", "rubles", "rouble", "roubles", "рубль",
        "рубля", "рублей")},
    **{w: "unit:gbp" for w in ("gbp",)},
    **{w: "unit:pound" for w in (
        "pound", "pounds", "фунт", "фунта", "фунтов")},
    **{w: "unit:km" for w in (
        "km", "км", "kilometer", "kilometers", "kilometre",
        "kilometres", "километр", "километра", "километров",
        "километры")},
    **{w: "unit:mile" for w in (
        "mile", "miles", "миля", "мили", "миль", "милю")},
    **{w: "unit:m" for w in (
        "meter", "meters", "metre", "metres", "метр", "метра",
        "метров", "метры")},
    **{w: "unit:foot" for w in (
        "foot", "feet", "фут", "фута", "футов")},
    **{w: "unit:cm" for w in (
        "cm", "см", "centimeter", "centimeters", "centimetre",
        "centimetres", "сантиметр", "сантиметра", "сантиметров")},
    **{w: "unit:mm" for w in (
        "mm", "мм", "millimeter", "millimeters", "millimetre",
        "millimetres", "миллиметр", "миллиметра", "миллиметров")},
    **{w: "unit:kg" for w in (
        "kg", "кг", "kilogram", "kilograms", "килограмм",
        "килограмма", "килограммов")},
    **{w: "unit:g" for w in (
        "gram", "grams", "грамм", "грамма", "граммов")},
    **{w: "unit:tonne" for w in (
        "ton", "tons", "tonne", "tonnes", "тонна", "тонны", "тонн")},
    **{w: "unit:litre" for w in (
        "liter", "liters", "litre", "litres", "литр", "литра",
        "литров", "литры")},
    **{w: "unit:gallon" for w in (
        "gallon", "gallons", "галлон", "галлона", "галлонов")},    # Seventh-wave axes/units (2026-12-16): comparatives, period
    # frequency, majority/many/few and the next ring of currency/
    # measure units flipped or dropped silently ("10 yen" on
    # "10 yuan", "10 watts" on "10 volts", "daily" on "weekly",
    # "bigger" on "smaller", "большинство" on "меньшинство";
    # dropped "10 tenge/cents/permille" on bare "10" confirmed too).
    # RU раньше/позже and выше/ниже stay with the outdated/bound
    # layers (earlier regression), EN earlier/later are poles here.
    **{w: "dir:often" for w in ("frequently",)},
    **{w: "dir:rarely" for w in ("seldom",)},
    **{w: "dir:usually" for w in ("usually", "mostly", "обычно")},
    **{w: "dir:hourly" for w in ("hourly", "ежечасно")},
    **{w: "dir:daily" for w in ("daily", "ежедневно")},
    **{w: "dir:weekly" for w in ("weekly", "еженедельно")},
    **{w: "dir:monthly" for w in ("monthly", "ежемесячно")},
    **{w: "dir:yearly" for w in ("annually", "yearly", "ежегодно")},
    **{w: "quant:majority" for w in (
        "majority", "большинство", "большинства", "большинством")},
    **{w: "quant:minority" for w in (
        "minority", "меньшинство", "меньшинства", "меньшинством")},
    **{w: "quant:many" for w in ("many", "most", "многие", "многих")},
    **{w: "quant:few" for w in ("few", "немногие", "немногих")},
    **{w: "dir:bigger" for w in ("bigger", "larger")},
    **{w: "dir:smaller" for w in ("smaller",)},
    **{w: "dir:longer" for w in ("longer", "длиннее")},
    **{w: "dir:shorter" for w in ("shorter", "короче")},
    **{w: "dir:wider" for w in ("wider", "шире")},
    **{w: "dir:narrower" for w in ("narrower", "уже")},
    **{w: "dir:deeper" for w in ("deeper", "глубже")},
    **{w: "dir:shallower" for w in ("shallower", "мельче")},
    **{w: "dir:heavier" for w in ("heavier", "тяжелее")},
    **{w: "dir:lighter" for w in ("lighter", "легче")},
    **{w: "dir:hotter" for w in ("hotter", "warmer", "теплее", "жарче")},
    **{w: "dir:colder" for w in ("colder", "cooler", "холоднее")},
    **{w: "dir:richer" for w in ("richer", "богаче")},
    **{w: "dir:poorer" for w in ("poorer", "беднее")},
    **{w: "dir:stronger" for w in ("stronger", "сильнее")},
    **{w: "dir:weaker" for w in ("weaker", "слабее")},
    **{w: "dir:faster" for w in ("faster", "быстрее")},
    **{w: "dir:slower" for w in ("slower", "медленнее")},
    **{w: "dir:earlier" for w in ("earlier",)},
    **{w: "dir:later" for w in ("later",)},
    **{w: "dir:nearer" for w in ("nearer", "closer", "ближе")},
    **{w: "dir:farther" for w in ("farther", "further", "дальше")},
    **{w: "dir:better" for w in ("better", "лучше")},
    **{w: "dir:worse" for w in ("worse", "хуже")},
    **{w: "dir:cheaper" for w in ("cheaper", "дешевле")},
    **{w: "dir:pricier" for w in ("pricier", "дороже")},
    **{w: "dir:brighter" for w in ("brighter", "светлее")},
    **{w: "dir:darker" for w in ("darker", "темнее")},
    **{w: "dir:more" for w in ("больше",)},
    **{w: "dir:less" for w in ("меньше",)},
    **{w: "unit:yen" for w in (
        "yen", "иена", "иены", "иен")},
    **{w: "unit:yuan" for w in (
        "yuan", "юань", "юаня", "юаней")},
    **{w: "unit:franc" for w in (
        "franc", "francs", "франк", "франка", "франков")},
    **{w: "unit:krona" for w in (
        "krona", "kronor", "крона", "кроны", "крон")},
    **{w: "unit:zloty" for w in (
        "zloty", "злотый", "злотых")},
    **{w: "unit:hryvnia" for w in (
        "hryvnia", "hryvnias", "гривна", "гривны", "гривен")},
    **{w: "unit:tenge" for w in ("tenge", "тенге")},
    **{w: "unit:cent" for w in (
        "cent", "cents", "цент", "цента", "центов")},
    **{w: "unit:kopeck" for w in (
        "kopeck", "kopecks", "копейка", "копейки", "копеек")},
    **{w: "unit:lira" for w in (
        "lira", "liras", "лира", "лиры", "лир")},
    **{w: "unit:rupee" for w in (
        "rupee", "rupees", "рупия", "рупии", "рупий")},
    **{w: "unit:peso" for w in ("peso", "pesos", "песо")},
    **{w: "unit:watt" for w in (
        "watt", "watts", "ватт", "ватта")},
    **{w: "unit:kilowatt" for w in (
        "kilowatt", "kilowatts", "киловатт", "киловатта")},
    **{w: "unit:megawatt" for w in (
        "megawatt", "megawatts", "мегаватт", "мегаватта")},
    **{w: "unit:volt" for w in (
        "volt", "volts", "вольт", "вольта")},
    **{w: "unit:ampere" for w in (
        "ampere", "amperes", "ампер", "ампера")},
    **{w: "unit:hectare" for w in (
        "hectare", "hectares", "гектар", "гектара", "гектаров")},
    **{w: "unit:acre" for w in (
        "acre", "acres", "акр", "акра", "акров")},
    **{w: "unit:byte" for w in (
        "byte", "bytes", "байт", "байта", "байтов")},
    **{w: "unit:bit" for w in (
        "bit", "bits", "бит", "бита", "битов")},
    **{w: "unit:kilobyte" for w in (
        "kilobyte", "kilobytes", "килобайт", "килобайта")},
    **{w: "unit:megabyte" for w in (
        "megabyte", "megabytes", "мегабайт", "мегабайта")},
    **{w: "unit:gigabyte" for w in (
        "gigabyte", "gigabytes", "гигабайт", "гигабайта")},
    **{w: "unit:terabyte" for w in (
        "terabyte", "terabytes", "терабайт", "терабайта")},
    **{w: "unit:permille" for w in ("permille", "промилле")},
    **{w: "unit:decade" for w in (
        "decade", "decades", "десятилетие", "десятилетия",
        "десятилетий")},
    **{w: "unit:century" for w in (
        "century", "centuries", "веков")},
    **{w: "unit:night" for w in (
        "night", "nights", "ночь", "ночи", "ночей")},
    **{w: "unit:milligram" for w in (
        "milligram", "milligrams", "миллиграмм", "миллиграмма",
        "миллиграммов")},
    **{w: "unit:ounce" for w in (
        "ounce", "ounces", "унция", "унции", "унций")},
    **{w: "unit:inch" for w in (
        "inch", "inches", "дюйм", "дюйма", "дюймов")},
    **{w: "unit:yard" for w in (
        "yard", "yards", "ярд", "ярда", "ярдов")},
    **{w: "unit:knot" for w in (
        "knot", "knots", "узел", "узла", "узлов")},
    **{w: "unit:millilitre" for w in (
        "millilitre", "millilitres", "milliliter", "milliliters",
        "миллилитр", "миллилитра", "миллилитров")},
    **{w: "unit:calorie" for w in (
        "calorie", "calories", "калория", "калории", "калорий")},
    # Seventh-wave numeric forms (2026-12-16): dozen/quarter state an
    # exact quantity and minus/plus an exact sign, but none carried a
    # label -- "a dozen people and 5 dogs" confirmed "10 people and
    # 5 dogs", "minus 10" confirmed bare "10" in tier-1.
    **{w: "dir:dozen" for w in (
        "dozen", "дюжина", "дюжины", "дюжину", "дюжиной")},
    **{w: "dir:quarter" for w in (
        "quarter", "quarters", "четверть", "четверти")},
    **{w: "dir:minus" for w in ("minus", "минус")},
    **{w: "dir:plus" for w in ("plus", "плюс")},
    # Eighth-wave axes/units (2026-12-16): superlatives, weekdays and
    # bare months, spring/autumn, noon/midnight, front/back, degree/
    # certainty, sequence and the next ring of measure/count units
    # flipped or dropped silently ("biggest" on "smallest", "monday"
    # on "tuesday", "january" on "february" in derivation, "dinars"
    # on "dirhams", "likely" on "unlikely"). EN may/march stay
    # excluded (modal/verb); pure intensifiers very/очень are not
    # poles. Synced between answer_verifier and verifier.
    **{w: "dir:biggest" for w in (
        "biggest", "largest", "большийший", "наибольший")},
    **{w: "dir:smallest" for w in ("smallest", "наименьший")},
    **{w: "dir:oldest" for w in ("oldest", "старейший")},
    **{w: "dir:youngest" for w in ("youngest",)},
    **{w: "dir:nearest" for w in ("nearest", "ближайший")},
    **{w: "dir:farthest" for w in (
        "farthest", "furthest", "дальнейший")},
    **{w: "dir:fastest" for w in ("fastest", "быстрейший")},
    **{w: "dir:slowest" for w in ("slowest", "медленнейший")},
    **{w: "dir:strongest" for w in ("strongest", "сильнейший")},
    **{w: "dir:weakest" for w in ("weakest", "слабейший")},
    **{w: "dir:richest" for w in ("richest", "богатейший")},
    **{w: "dir:poorest" for w in ("poorest", "беднейший")},
    **{w: "dir:longest" for w in ("longest", "длиннейший")},
    **{w: "dir:shortest" for w in ("shortest", "кратчайший")},
    **{w: "dir:widest" for w in ("widest", "широчайший")},
    **{w: "dir:narrowest" for w in ("narrowest", "узчайший")},
    **{w: "dir:deepest" for w in ("deepest", "глубочайший")},
    **{w: "dir:shallowest" for w in ("shallowest",)},
    **{w: "dir:heaviest" for w in ("heaviest", "тяжелейший")},
    **{w: "dir:lightest" for w in ("lightest", "легчайший")},
    **{w: "dir:hottest" for w in ("hottest", "жарчайший")},
    **{w: "dir:coldest" for w in ("coldest", "холоднейший")},
    **{w: "dir:brightest" for w in ("brightest", "ярчайший")},
    **{w: "dir:darkest" for w in ("darkest", "темнейший")},
    **{w: "dir:cheapest" for w in ("cheapest", "дешевейший")},
    **{w: "dir:priciest" for w in ("priciest", "дорожайший")},
    **{w: "dir:tallest" for w in ("tallest", "высочайший")},
    **{w: "dir:lowest_ru" for w in ("низший",)},
    **{w: "dir:most_super" for w in ("самый", "наиболее")},
    **{w: "dir:least_super" for w in ("наименее", "least")},
    **{w: "cal:monday" for w in (
        "monday", "понедельник", "понедельника", "понедельнике")},
    **{w: "cal:tuesday" for w in ("tuesday", "вторник", "вторника")},
    **{w: "cal:wednesday" for w in ("wednesday", "среда", "среду")},
    **{w: "cal:thursday" for w in ("thursday", "четверг", "четверга")},
    **{w: "cal:friday" for w in ("friday", "пятница", "пятницу")},
    **{w: "cal:saturday" for w in ("saturday", "суббота", "субботу")},
    **{w: "cal:sunday" for w in (
        "sunday", "воскресенье", "воскресенья")},
    **{w: "cal:january" for w in ("january", "январь", "января")},
    **{w: "cal:february" for w in ("february", "февраль", "февраля")},
    **{w: "cal:march_ru" for w in ("март", "марта")},
    **{w: "cal:april" for w in ("april", "апрель", "апреля")},
    **{w: "cal:may_ru" for w in ("май", "мая")},
    **{w: "cal:june" for w in ("june", "июнь", "июня")},
    **{w: "cal:july" for w in ("july", "июль", "июля")},
    **{w: "cal:august" for w in ("august", "август", "августа")},
    **{w: "cal:september" for w in (
        "september", "сентябрь", "сентября")},
    **{w: "cal:october" for w in ("october", "октябрь", "октября")},
    **{w: "cal:november" for w in ("november", "ноябрь", "ноября")},
    **{w: "cal:december" for w in ("december", "декабрь", "декабря")},
    **{w: "dir:spring" for w in ("весна", "весной", "весны")},
    **{w: "dir:autumn" for w in (
        "autumn", "осень", "осенью", "осени")},
    **{w: "dir:noon" for w in ("noon", "полдень")},
    **{w: "dir:midnight" for w in ("midnight", "полночь")},
    **{w: "dir:above_ru" for w in ("сверху",)},
    **{w: "dir:below_ru" for w in ("снизу",)},
    **{w: "dir:front" for w in ("front", "спереди")},
    **{w: "dir:back" for w in ("back", "сзади")},
    **{w: "dir:extremely" for w in ("extremely", "крайне")},
    **{w: "dir:barely" for w in ("barely", "слегка")},
    **{w: "dir:almost" for w in ("almost", "почти")},
    **{w: "dir:hardly" for w in ("hardly",)},
    **{w: "dir:exactly" for w in ("exactly", "точно", "ровно")},
    **{w: "dir:approximately" for w in (
        "approximately", "roughly", "примерно")},
    **{w: "dir:likely" for w in ("likely", "вероятно")},
    **{w: "dir:unlikely" for w in ("unlikely", "невероятно")},
    **{w: "dir:initial" for w in ("initial", "начальный", "начальная")},
    **{w: "dir:final" for w in ("final", "конечный", "конечная")},
    **{w: "dir:beginning" for w in (
        "beginning", "начало", "старт", "start")},
    **{w: "dir:ending" for w in (
        "ending", "конец", "финиш", "finish")},
    **{w: "unit:dinar" for w in (
        "dinar", "dinars", "динар", "динара", "динаров")},
    **{w: "unit:dirham" for w in (
        "dirham", "dirhams", "дирхам", "дирхама", "дирхамов")},
    **{w: "unit:pint" for w in (
        "pint", "pints", "пинта", "пинты", "пинт")},
    **{w: "unit:barrel" for w in (
        "barrel", "barrels", "баррель", "барреля", "баррелей")},
    **{w: "unit:newton" for w in (
        "newton", "newtons", "ньютон", "ньютона", "ньютонов")},
    **{w: "unit:joule" for w in (
        "joule", "joules", "джоуль", "джоуля", "джоулей")},
    **{w: "unit:pascal" for w in (
        "pascal", "pascals", "паскаль", "паскаля", "паскалей")},
    **{w: "unit:bar" for w in ("bar", "bars", "бар", "бара", "баров")},
    **{w: "unit:kelvin" for w in (
        "kelvin", "кельвин", "кельвина", "кельвинов")},
    **{w: "unit:celsius" for w in ("celsius", "цельсия", "цельсию")},
    **{w: "unit:fahrenheit" for w in (
        "fahrenheit", "фаренгейта", "фаренгейту")},
    **{w: "unit:frame" for w in (
        "frame", "frames", "кадр", "кадра", "кадров")},
    **{w: "unit:second" for w in (
        "second", "seconds", "sec", "secs", "секунда", "секунды", "секунд", "сек")},
    **{w: "unit:page" for w in (
        "page", "pages", "страница", "страницы", "страниц")},
    **{w: "unit:chapter" for w in (
        "chapter", "chapters", "глава", "главы", "глав")},
    **{w: "unit:volume" for w in (
        "volume", "volumes", "том", "тома", "томов")},
    **{w: "unit:floor" for w in (
        "floor", "floors", "этаж", "этажа", "этажей")},
    **{w: "unit:room" for w in (
        "room", "rooms", "комната", "комнаты", "комнат")},
    **{w: "unit:seat" for w in (
        "seat", "seats", "место", "места", "мест")},
    **{w: "unit:row" for w in ("row", "rows", "ряд", "ряда", "рядов")},
    **{w: "unit:pair" for w in ("pair", "pairs", "пара", "пары", "пар")},
    **{w: "unit:piece" for w in (
        "piece", "pieces", "штука", "штуки", "штук")},
    **{w: "unit:dozens" for w in ("dozens",)},
    **{w: "unit:hundreds" for w in (
        "hundreds", "сотня", "сотни", "сотен")},
    **{w: "unit:thousands" for w in ("thousands", "тысяч")},
    **{w: "unit:fortnight" for w in ("fortnight", "fortnights")},
    **{w: "dir:quarter" for w in ("четвертей",)},
    **{w: "dir:half" for w in ("половин",)},
    **{w: "unit:lira" for w in ("lire",)},
    # Ninth-wave axes (2026-12-16): colours and materials (closed
    # attribute sets), RU nominative-singular kinship/roles (only
    # oblique/plural forms were labelled: мать/отец, брат/сестра,
    # сын/дочь, муж/жена, врач/учитель), ё-forms of quality poles
    # (тяжёлый/лёгкий, тёмный, мёртвый, живой), today/сегодня and
    # event/concept antonyms (war/peace, birth/death, wedding/
    # divorce, arrival/departure, вход/выход, question/answer,
    # problem/solution, cause/effect, theory/practice, past/
    # future, memory/forgetting, правда/ложь in tier-1) flipped
    # silently (64/108 probed pairs CONFIRMED in at least one
    # layer). Generic open-class nouns (dog/cat, book/film) stay
    # unlabelled: no finite dictionary closes them. Synced
    # between answer_verifier and verifier.
    **{w: "dir:red" for w in ("red", "красный", "красная", "красное")},
    **{w: "dir:blue" for w in ("blue", "синий", "синяя", "синее")},
    **{w: "dir:green" for w in (
        "green", "зелёный", "зеленый", "зелёная", "зеленая")},
    **{w: "dir:yellow" for w in (
        "yellow", "жёлтый", "желтый", "жёлтая", "желтая")},
    **{w: "dir:black" for w in (
        "black", "чёрный", "черный", "чёрная", "черная")},
    **{w: "dir:white" for w in ("white", "белый", "белая", "белое")},
    **{w: "dir:orange" for w in ("orange", "оранжевый", "оранжевая")},
    **{w: "dir:purple" for w in (
        "purple", "фиолетовый", "фиолетовая")},
    **{w: "dir:pink" for w in ("pink", "розовый", "розовая")},
    **{w: "dir:brown" for w in ("brown", "коричневый", "коричневая")},
    **{w: "dir:grey" for w in ("grey", "gray", "серый", "серая")},
    **{w: "dir:gold" for w in ("gold", "золото", "золота")},
    **{w: "dir:silver" for w in ("silver", "серебро", "серебра")},
    **{w: "dir:copper" for w in ("copper", "медь", "меди")},
    **{w: "dir:bronze" for w in ("bronze", "бронза", "бронзы")},
    **{w: "dir:wood" for w in ("wood", "древесина", "древесины")},
    **{w: "dir:iron" for w in ("iron", "железо", "железа")},
    **{w: "dir:glass" for w in ("glass", "стекло", "стекла")},
    **{w: "dir:plastic" for w in ("plastic", "пластик", "пластика")},
    **{w: "dir:mothers" for w in ("мать",)},
    **{w: "dir:fathers" for w in ("отец",)},
    **{w: "dir:brothers" for w in ("брат",)},
    **{w: "dir:sisters" for w in ("сестра",)},
    **{w: "dir:sons" for w in ("сын",)},
    **{w: "dir:daughters" for w in ("дочь",)},
    **{w: "dir:husbands" for w in ("муж",)},
    **{w: "dir:wives" for w in ("жена",)},
    **{w: "dir:doctors" for w in ("врач",)},
    **{w: "dir:teachers" for w in ("учитель",)},
    **{w: "dir:students" for w in ("ученик",)},
    **{w: "dir:patients" for w in ("пациент",)},
    **{w: "dir:adults" for w in ("adult", "adults", "взрослый",
                                 "взрослая", "взрослые")},
    **{w: "dir:children" for w in (
        "child", "children", "ребёнок", "ребенок", "дети")},
    **{w: "dir:alive" for w in ("живой", "живая", "живые")},
    **{w: "dir:dead" for w in ("мёртвый", "мёртвая", "мёртвые")},
    **{w: "dir:open" for w in ("открытый", "открытая", "открыто")},
    **{w: "dir:closed" for w in (
        "закрытый", "закрытая", "закрыто")},
    **{w: "dir:free_ru" for w in (
        "бесплатный", "бесплатная", "бесплатно")},
    **{w: "dir:paid" for w in ("платный", "платная", "платно")},
    **{w: "dir:bright" for w in ("светлый", "светлая", "светло")},
    **{w: "dir:dark" for w in ("тёмный", "тёмная", "тёмно")},
    **{w: "dir:heavy" for w in ("тяжёлый", "тяжёлая")},
    **{w: "dir:light" for w in ("лёгкий", "лёгкая")},
    **{w: "dir:correct" for w in (
        "correct", "правильный", "правильная", "правильно")},
    **{w: "dir:wrong" for w in (
        "wrong", "неправильный", "неправильная", "неправильно")},
    **{w: "dir:mandatory" for w in (
        "mandatory", "обязательный", "обязательная", "обязательно")},
    **{w: "dir:optional" for w in (
        "optional", "необязательный", "необязательная")},
    **{w: "dir:legal" for w in (
        "legal", "законный", "законная", "законно")},
    **{w: "dir:illegal" for w in (
        "illegal", "незаконный", "незаконная", "незаконно")},
    **{w: "dir:guilty" for w in ("guilty", "виновный", "виновная",
                                  "виновен", "виновна")},
    **{w: "dir:innocent" for w in (
        "innocent", "невиновный", "невиновная", "невиновен")},
    **{w: "dir:war" for w in ("war", "война", "войны", "войну")},
    **{w: "dir:peace" for w in ("peace", "мир", "мира")},
    **{w: "dir:birth" for w in ("birth", "рождение", "рождения")},
    **{w: "dir:death" for w in ("death", "смерть", "смерти")},
    **{w: "dir:wedding" for w in ("wedding", "свадьба", "свадьбы")},
    **{w: "dir:divorce" for w in ("divorce", "развод", "развода")},
    **{w: "dir:arrival" for w in (
        "arrival", "прибытие", "прибытия", "прилёт", "прилет")},
    **{w: "dir:departure" for w in (
        "departure", "отправление", "отправления", "вылет")},
    **{w: "dir:entrance" for w in ("entrance", "вход", "входа")},
    **{w: "dir:exit" for w in ("exit", "выход", "выхода")},
    **{w: "dir:question" for w in (
        "question", "questions", "вопрос", "вопроса", "вопросы")},
    # "answer/ответ" stays unlabelled: ubiquitous in honest
    # paraphrase ("450 ответов"); the question label alone makes
    # a question/answer flip abstain from either side.
    **{w: "dir:problem" for w in (
        "problem", "problems", "проблема", "проблемы")},
    **{w: "dir:solution" for w in (
        "solution", "solutions", "решение", "решения")},
    **{w: "dir:cause" for w in ("cause", "причина", "причины")},
    **{w: "dir:effect" for w in (
        "effect", "следствие", "следствия", "последствие")},
    **{w: "dir:theory" for w in ("theory", "теория", "теории")},
    **{w: "dir:practice" for w in (
        "practice", "практика", "практики")},
    **{w: "dir:past" for w in ("past", "прошлое", "прошлого")},
    **{w: "dir:future" for w in ("future", "будущее", "будущего")},
    # "memory/память" stays unlabelled: core-domain word in
    # nearly every evidence line (also slowed the many-claims
    # path); the forgetting label alone makes the flip abstain.
    **{w: "dir:forgetting" for w in (
        "forgetting", "забвение", "забвения")},
    # "today/сегодня" stays unlabelled: honest sentence starter
    # ("Сегодня в каноне 450 ответов"); tomorrow/yesterday labels
    # already make a today-flip abstain.
    **{w: "dir:truth_ru" for w in ("истина", "истины", "правда",
                                    "правды")},
    **{w: "dir:lie_ru" for w in ("ложь", "лжи")},
    **{w: "dir:circle" for w in ("circle", "круг", "круга")},
    **{w: "dir:square" for w in ("square", "квадрат", "квадрата")},
    **{w: "dir:sun" for w in ("sun", "солнце", "солнца")},
    **{w: "dir:moon" for w in ("moon", "луна", "луны")},
    # Tenth-wave axes (2026-12-16): closed geographic/astronomic/
    # language sets (continents, oceans, planets, languages,
    # intercardinal compass points), RU royal/gender roles and
    # everyday quality antonyms (good/bad, same/different,
    # honest/dishonest, polite/rude, thick/thin, useful/useless,
    # important/unimportant, natural/artificial, real/fake,
    # serious/funny, brave/cowardly, direct/indirect, inner/outer,
    # clockwise/counterclockwise, позитивный/негативный,
    # прямой/косвенный, хороший/плохой, одинаковый/разный,
    # присутствующий/отсутствующий, истинный/ложный in tier-1)
    # flipped silently: 56/122 probed pairs CONFIRMED in at least
    # one layer, most in all three. Cardinal north/south/east/west
    # and север/юг/восток/запад were already labelled; the
    # intercardinal compounds were not. Synced between
    # answer_verifier and verifier.
    **{w: "dir:northeast" for w in ("northeast", "north-east")},
    **{w: "dir:southwest" for w in ("southwest", "south-west")},
    **{w: "dir:northwest" for w in ("northwest", "north-west")},
    **{w: "dir:southeast" for w in ("southeast", "south-east")},
    **{w: "dir:europe" for w in ("europe", "европа", "европы", "европе")},
    **{w: "dir:asia" for w in ("asia", "азия", "азии")},
    **{w: "dir:africa" for w in ("africa", "африка", "африки")},
    **{w: "dir:america" for w in ("america", "америка", "америки")},
    **{w: "dir:australia" for w in (
        "australia", "австралия", "австралии")},
    **{w: "dir:antarctica" for w in (
        "antarctica", "антарктида", "антарктиды")},
    **{w: "dir:atlantic" for w in (
        "atlantic", "атлантический", "атлантического")},
    **{w: "dir:pacific" for w in ("pacific", "тихий", "тихого")},
    **{w: "dir:indian_ocean" for w in ("indian", "индийский")},
    **{w: "dir:arctic" for w in ("arctic", "арктический", "северный")},
    **{w: "dir:mars" for w in ("mars", "марс", "марса")},
    **{w: "dir:venus" for w in ("venus", "венера", "венеры")},
    **{w: "dir:jupiter" for w in ("jupiter", "юпитер", "юпитера")},
    **{w: "dir:saturn" for w in ("saturn", "сатурн", "сатурна")},
    **{w: "dir:mercury" for w in ("mercury", "меркурий", "меркурия")},
    **{w: "dir:neptune" for w in ("neptune", "нептун", "нептуна")},
    **{w: "dir:uranus" for w in ("uranus", "уран", "урана")},
    **{w: "dir:english_lang" for w in (
        "english", "английский", "английского")},
    **{w: "dir:german_lang" for w in (
        "german", "немецкий", "немецкого")},
    **{w: "dir:russian_lang" for w in (
        "russian", "русский", "русского")},
    **{w: "dir:french_lang" for w in (
        "french", "французский", "французского")},
    **{w: "dir:spanish_lang" for w in (
        "spanish", "испанский", "испанского")},
    **{w: "dir:italian_lang" for w in (
        "italian", "итальянский", "итальянского")},
    **{w: "dir:prince" for w in ("prince", "принц", "принца")},
    **{w: "dir:princess" for w in (
        "princess", "принцесса", "принцессы")},
    **{w: "dir:actor" for w in ("actor", "actors", "актёр", "актер")},
    **{w: "dir:actress" for w in (
        "actress", "actresses", "актриса", "актрисы")},
    **{w: "dir:boy_ru" for w in ("мальчик", "мальчика", "мальчики")},
    **{w: "dir:girl_ru" for w in ("девочка", "девочки", "девочек")},
    **{w: "dir:king_ru" for w in ("король", "короля", "короли")},
    **{w: "dir:queen_ru" for w in ("королева", "королевы", "королев")},
    **{w: "dir:inner" for w in ("inner",)},
    **{w: "dir:outer" for w in ("outer",)},
    **{w: "dir:positive_ru" for w in (
        "позитивный", "позитивная", "позитивно")},
    **{w: "dir:negative_ru" for w in (
        "негативный", "негативная", "негативно")},
    **{w: "dir:direct" for w in ("direct", "directly")},
    **{w: "dir:indirect" for w in ("indirect", "indirectly")},
    **{w: "dir:direct_ru" for w in (
        "прямой", "прямая", "прямое", "прямо")},
    **{w: "dir:indirect_ru" for w in (
        "косвенный", "косвенная", "косвенно")},
    **{w: "dir:honest" for w in (
        "honest", "honestly", "честный", "честная", "честно")},
    **{w: "dir:dishonest" for w in (
        "dishonest", "нечестный", "нечестная", "нечестно")},
    **{w: "dir:polite" for w in (
        "polite", "politely", "вежливый", "вежливая", "вежливо")},
    **{w: "dir:rude" for w in (
        "rude", "rudely", "грубый", "грубая", "грубо")},
    **{w: "dir:thick" for w in (
        "thick", "толстый", "толстая", "толстое")},
    **{w: "dir:thin" for w in ("thin", "тонкий", "тонкая", "тонкое")},
    **{w: "dir:good" for w in ("good",)},
    **{w: "dir:bad" for w in ("bad", "badly")},
    **{w: "dir:good_ru" for w in (
        "хороший", "хорошая", "хорошее", "хорошо")},
    **{w: "dir:bad_ru" for w in ("плохой", "плохая", "плохое", "плохо")},
    **{w: "dir:true_ru" for w in (
        "истинный", "истинная", "истинно")},
    **{w: "dir:false_ru" for w in ("ложный", "ложная", "ложно")},
    **{w: "dir:same" for w in ("same",)},
    **{w: "dir:different" for w in ("different", "differently")},
    **{w: "dir:same_ru" for w in (
        "одинаковый", "одинаковая", "одинаково")},
    **{w: "dir:different_ru" for w in ("разный", "разная", "разные")},
    **{w: "dir:present_ru" for w in (
        "присутствующий", "присутствующая", "присутствующие")},
    **{w: "dir:absent_ru" for w in (
        "отсутствующий", "отсутствующая", "отсутствующие")},
    **{w: "dir:useful" for w in (
        "useful", "полезный", "полезная", "полезно")},
    **{w: "dir:useless" for w in (
        "useless", "бесполезный", "бесполезная", "бесполезно")},
    **{w: "dir:important" for w in (
        "important", "важный", "важная", "важно")},
    **{w: "dir:unimportant" for w in (
        "unimportant", "неважный", "неважная", "неважно")},
    **{w: "dir:natural" for w in (
        "natural", "естественный", "естественная", "естественно")},
    **{w: "dir:artificial" for w in (
        "artificial", "искусственный", "искусственная",
        "искусственно")},
    **{w: "dir:real" for w in ("real", "настоящий", "настоящая")},
    **{w: "dir:fake" for w in ("fake", "фальшивый", "фальшивая")},
    **{w: "dir:clockwise" for w in ("clockwise",)},
    **{w: "dir:counterclockwise" for w in (
        "counterclockwise", "anticlockwise")},
    **{w: "dir:serious" for w in (
        "serious", "серьёзный", "серьезный", "серьёзная",
        "серьезная", "серьёзно", "серьезно")},
    **{w: "dir:funny" for w in (
        "funny", "смешной", "смешная", "смешно")},
    **{w: "dir:brave" for w in (
        "brave", "смелый", "смелая", "смело")},
    **{w: "dir:cowardly" for w in (
        "cowardly", "трусливый", "трусливая", "трусливо")},
    # Eleventh-wave axes (2026-12-16): verb base/infinitive forms
    # (past/participle poles existed, add/remove, include/exclude,
    # купить/продать, выиграть/проиграть, принять/отклонить,
    # отправить/получить, открыть/закрыть, начать/закончить,
    # увеличить/уменьшить did not), missing verb axes (teach/
    # learn, remember/forget, love/hate, agree/disagree, allow/
    # forbid, connect/disconnect, lock/unlock, upload/download,
    # push/pull, approve/deny), closed sets (earth/air, fire/
    # water, solid/liquid/gas, rook/bishop, knight/pawn, hearts/
    # spades, clubs/diamonds, мажор/минор) and quality poles
    # (urban/rural, ancient/modern, general/specific, smooth/
    # rough, deep/shallow, wide/narrow, ready/unready, necessary/
    # unnecessary, formal/informal, главный/второстепенный,
    # твёрдый/жидкий) flipped silently: 59/130 probed pairs
    # CONFIRMED in at least one layer, most in all three.
    # "like"/"show"/"земля"/"разрешает" stay unlabelled
    # (ubiquitous in honest rewording); dislike/hide/скрыть/
    # воздух/запрещает alone abstain those flips.
    # Synced between answer_verifier and verifier.
    **{w: "dir:approved" for w in (
        "approve", "approved", "approves", "approval",
        "одобрить", "одобрил", "одобрила", "одобрено")},
    **{w: "dir:denied" for w in (
        "deny", "denied", "denies", "denial")},
    **{w: "dir:added" for w in (
        "add", "adds", "adding", "добавить", "добавил",
        "добавила", "добавляет")},
    **{w: "dir:removed" for w in (
        "remove", "removes", "removal", "delete", "deleted",
        "deletes", "deletion", "удалить", "удалил", "удалила",
        "удаляет")},
    **{w: "dir:created" for w in (
        "create", "created", "creates", "creation",
        "создать", "создал", "создала", "создаёт", "создает")},
    **{w: "dir:teach" for w in (
        "teach", "taught", "teaches", "teaching",
        "учить", "учил", "учила", "учит")},
    **{w: "dir:learn" for w in (
        "learn", "learned", "learnt", "learns", "learning",
        "учиться", "учился", "училась", "выучить", "выучил")},
    **{w: "dir:remember" for w in (
        "remember", "remembered", "remembers",
        "помнить", "помнил", "помнила", "помнит")},
    **{w: "dir:forget" for w in (
        "forget", "forgot", "forgets", "forgotten",
        "забыть", "забыл", "забыла", "забывает")},
    **{w: "dir:love" for w in (
        "love", "loved", "loves", "любить", "любит", "любил",
        "любила")},
    **{w: "dir:hate" for w in (
        "hate", "hated", "hates", "ненавидеть", "ненавидит",
        "ненавидел", "ненавидела")},
    **{w: "dir:dislike" for w in ("dislike", "disliked", "dislikes")},
    **{w: "dir:agree" for w in (
        "agree", "agreed", "agrees", "agreement",
        "согласиться", "согласился", "согласилась", "согласен",
        "согласна", "согласны")},
    **{w: "dir:disagree" for w in (
        "disagree", "disagreed", "disagrees", "disagreement")},
    **{w: "dir:may" for w in (
        "allow", "allowed", "allows", "разрешить", "разрешил",
        "разрешила")},
    **{w: "dir:forbidden" for w in (
        "forbid", "forbidden", "forbids", "banned",
        "запретить", "запретил", "запретила", "запрещает",
        "запрещено", "запрещена", "запрещён", "запрещен")},
    **{w: "dir:included" for w in (
        "include", "including", "включить", "включил",
        "включила", "включает")},
    **{w: "dir:excluded" for w in (
        "exclude", "excluding", "исключить", "исключил",
        "исключила", "выключить", "выключил", "выключила",
        "выключает")},
    **{w: "dir:connected" for w in (
        "connect", "connected", "connects", "connection",
        "подключить", "подключил", "подключила", "подключено")},
    **{w: "dir:disconnected" for w in (
        "disconnect", "disconnected", "disconnects",
        "отключить", "отключил", "отключила", "отключено")},
    **{w: "dir:locked" for w in (
        "lock", "locked", "locks", "заблокировать",
        "заблокировал", "заблокировано")},
    **{w: "dir:unlocked" for w in (
        "unlock", "unlocked", "unlocks", "разблокировать",
        "разблокировал", "разблокировано")},
    **{w: "dir:upload" for w in (
        "upload", "uploaded", "uploads", "выгрузить",
        "выгрузил", "выгружено")},
    **{w: "dir:download" for w in (
        "download", "downloaded", "downloads", "скачать",
        "скачал", "скачала", "скачано")},
    **{w: "dir:push" for w in (
        "push", "pushed", "pushes", "толкать", "толкнул",
        "толкнула")},
    **{w: "dir:pull" for w in (
        "pull", "pulled", "pulls", "тянуть", "тянул", "тянула")},
    **{w: "dir:hidden" for w in (
        "hide", "hid", "hidden", "hiding", "скрыть", "скрыл",
        "скрыла", "скрытый", "скрытая", "скрыто")},
    **{w: "dir:buy" for w in ("купить", "покупать", "покупал")},
    **{w: "dir:sell" for w in ("продать", "продавать", "продавал")},
    **{w: "dir:won" for w in ("выиграть", "выигрывать", "победить")},
    **{w: "dir:lost" for w in ("проиграть", "проигрывать")},
    **{w: "dir:accepted" for w in (
        "принять", "принимать", "принял", "приняла")},
    **{w: "dir:rejected" for w in (
        "отклонить", "отклонять", "отклонил", "отклонила")},
    **{w: "dir:up" for w in ("увеличить", "увеличивать", "повысить")},
    **{w: "dir:down" for w in ("уменьшить", "уменьшать", "снизить")},
    **{w: "dir:sent" for w in (
        "отправить", "отправлять", "отправил", "отправила")},
    **{w: "dir:received" for w in (
        "получить", "получать", "получил", "получила")},
    **{w: "dir:open" for w in ("открыть", "открывать", "открывает")},
    **{w: "dir:closed" for w in (
        "закрыть", "закрывать", "закрывает")},
    **{w: "dir:started" for w in ("начать", "начинать", "начал")},
    **{w: "dir:finished" for w in (
        "закончить", "заканчивать", "закончил", "завершить")},
    **{w: "dir:ordinal3" for w in (
        "third", "третий", "третья", "третье", "третьего")},
    **{w: "dir:ordinal4" for w in (
        "fourth", "четвёртый", "четвертый", "четвёртая",
        "четвертая")},
    **{w: "dir:ordinal2" for w in (
        "второй", "вторая", "второе", "второго")},
    **{w: "dir:earth_elem" for w in (
        "earth",)},
    **{w: "dir:air_elem" for w in ("air", "воздух", "воздуха")},
    **{w: "dir:fire_elem" for w in ("огонь", "огня")},
    **{w: "dir:water_elem" for w in ("water", "вода", "воды")},
    **{w: "dir:solid" for w in (
        "solid", "твёрдый", "твёрдая")},
    **{w: "dir:liquid" for w in (
        "liquid", "жидкий", "жидкая", "жидкость")},
    **{w: "dir:gas" for w in ("gas", "газ", "газа")},
    **{w: "dir:rook" for w in ("rook", "ладья", "ладьи")},
    **{w: "dir:bishop" for w in ("bishop", "слон", "слона")},
    **{w: "dir:knight" for w in ("knight", "конь", "коня")},
    **{w: "dir:pawn" for w in ("pawn", "пешка", "пешки")},
    **{w: "dir:hearts" for w in ("hearts", "черви", "червей")},
    **{w: "dir:spades" for w in ("spades", "пики", "пик")},
    **{w: "dir:clubs" for w in ("clubs", "трефы", "треф")},
    **{w: "dir:diamonds" for w in ("diamonds", "бубны", "бубен")},
    **{w: "dir:major_ru" for w in ("мажор", "мажора", "мажорный")},
    **{w: "dir:minor_ru" for w in ("минор", "минора", "минорный")},
    **{w: "dir:urban" for w in (
        "urban", "городской", "городская", "городские")},
    **{w: "dir:rural" for w in (
        "rural", "сельский", "сельская", "сельские")},
    **{w: "dir:ancient" for w in (
        "ancient", "древний", "древняя", "древние")},
    **{w: "dir:modern" for w in (
        "modern", "современный", "современная", "современные")},
    **{w: "dir:general" for w in ("general", "общий", "общая")},
    **{w: "dir:specific" for w in (
        "specific", "конкретный", "конкретная")},
    **{w: "dir:main_ru" for w in (
        "главный", "главная", "главное", "главные")},
    **{w: "dir:secondary_ru" for w in (
        "второстепенный", "второстепенная", "второстепенное")},
    **{w: "dir:smooth" for w in (
        "smooth", "гладкий", "гладкая", "гладкое")},
    **{w: "dir:rough" for w in (
        "rough", "шершавый", "шершавая", "шероховатый")},
    **{w: "dir:deep" for w in (
        "deep", "глубокий", "глубокая", "глубокое")},
    **{w: "dir:shallow" for w in ("shallow",)},
    **{w: "dir:wide" for w in (
        "wide", "широкий", "широкая", "широкое")},
    **{w: "dir:narrow" for w in (
        "narrow", "узкий", "узкая", "узкое")},
    **{w: "dir:ready" for w in (
        "ready", "готовый", "готовая", "готов", "готова",
        "готовы")},
    **{w: "dir:unready" for w in (
        "unready", "неготовый", "неготовая", "неготов")},
    **{w: "dir:necessary" for w in (
        "necessary", "нужный", "нужная", "нужно", "нужен",
        "необходимый", "необходимая")},
    **{w: "dir:unnecessary" for w in (
        "unnecessary", "ненужный", "ненужная", "ненужно")},
    **{w: "dir:formal" for w in (
        "formal", "официальный", "официальная", "официально")},
    **{w: "dir:informal" for w in (
        "informal", "неофициальный", "неофициальная",
        "неофициально")},

    # Twelfth-wave axes (2026-12-16): German was wholly
    # unlabelled (groß/klein, schnell/langsam, offen/
    # geschlossen, montag/dienstag, norden/süden, kaufen/
    # verkaufen, erlaubt/verboten, könig/königin ...) and the
    # answer tokeniser alphabet [a-zäöüßа-яё] split umlaut words
    # (groß->gro, süden->s+den), so no German label could ever
    # match; math/geometry/grammar closed sets (sum/
    # difference, numerator/denominator, even/odd, parallel/
    # perpendicular, horizontal/vertical, finite/infinite,
    # singular/plural, masculine/feminine) and ordinals past
    # fourth (fifth/sixth, пятый/шестой, erster/zweiter)
    # flipped silently too: 95/136 probed pairs CONFIRMED in
    # at least one layer, most in all three. German poles
    # reuse the EN/RU labels (groß=dir:big), ß and ss
    # spellings both listed (tier-1 casefolds ß->ss).
    # Ubiquitous/polysemous partners stay unlabelled (alt=
    # EN alt, arm=EN arm, tag=EN tag, hell=EN hell, gut=EN
    # gut, по, простое=simple, единственное=only, stadt/dorf
    # open nouns); the marked partner alone abstains the
    # flip. Synced between answer_verifier and verifier.
    **{w: "dir:big" for w in (
        "groß", "gross", "große", "grosse", "großer",
        "grosser", "großen", "grossen")},
    **{w: "dir:small" for w in (
        "klein", "kleine", "kleiner", "kleinen")},
    **{w: "dir:fast" for w in ("schnell", "schnelle")},
    **{w: "dir:slow" for w in ("langsam", "langsame")},
    **{w: "dir:young" for w in ("jung", "junge")},
    **{w: "dir:new" for w in ("neu", "neue", "neuer", "neuen")},
    **{w: "dir:old" for w in ("alte", "alten", "altem")},
    **{w: "dir:open" for w in ("offen", "offene")},
    **{w: "dir:closed" for w in (
        "geschlossen", "geschlossene")},
    **{w: "dir:beginning" for w in ("anfang", "anfangs")},
    **{w: "dir:ending" for w in ("ende", "endes", "schluss")},
    **{w: "cal:monday" for w in ("montag", "montags")},
    **{w: "cal:tuesday" for w in ("dienstag", "dienstags")},
    **{w: "cal:wednesday" for w in (
        "mittwoch", "mittwochs")},
    **{w: "cal:thursday" for w in (
        "donnerstag", "donnerstags")},
    **{w: "cal:friday" for w in ("freitag", "freitags")},
    **{w: "cal:saturday" for w in (
        "samstag", "samstags", "sonnabend")},
    **{w: "cal:sunday" for w in ("sonntag", "sonntags")},
    **{w: "cal:january" for w in ("januar",)},
    **{w: "cal:february" for w in ("februar",)},
    **{w: "cal:march" for w in ("märz", "maerz")},
    **{w: "cal:may" for w in ("mai",)},
    **{w: "cal:june" for w in ("juni",)},
    **{w: "cal:july" for w in ("juli",)},
    **{w: "cal:october" for w in ("oktober",)},
    **{w: "cal:december" for w in ("dezember",)},
    **{w: "dir:north" for w in (
        "norden", "nord", "nördlich", "noerdlich")},
    **{w: "dir:south" for w in (
        "süden", "sueden", "süd", "sued", "südlich",
        "suedlich")},
    **{w: "dir:east" for w in ("osten", "ost", "östlich",
        "oestlich")},
    **{w: "dir:west" for w in ("westen", "westlich")},
    **{w: "dir:left" for w in ("links", "linke", "linker")},
    **{w: "dir:right" for w in (
        "rechts", "rechte", "rechter")},
    **{w: "dir:above" for w in ("oben", "наверху")},
    **{w: "dir:below" for w in ("unten", "внизу")},
    **{w: "dir:hot" for w in (
        "heiß", "heiss", "heiße", "heisse")},
    **{w: "dir:cold" for w in ("kalt", "kalte")},
    **{w: "dir:bad" for w in ("schlecht", "schlechte")},
    **{w: "dir:correct" for w in ("richtig", "richtige")},
    **{w: "dir:wrong" for w in ("falsch", "falsche")},
    **{w: "dir:true_de" for w in ("wahr", "wahre")},
    **{w: "dir:more" for w in ("mehr",)},
    **{w: "dir:less" for w in ("weniger",)},
    **{w: "dir:always" for w in ("immer",)},
    **{w: "neg" for w in ("nie", "niemals")},
    **{w: "quant:all" for w in ("alle",)},
    **{w: "dir:none_de" for w in (
        "keine", "kein", "keiner", "keinem", "keinen")},
    **{w: "dir:buy" for w in ("kaufen", "kauft", "kaufte")},
    **{w: "dir:sell" for w in (
        "verkaufen", "verkauft", "verkaufte")},
    **{w: "dir:won" for w in (
        "gewinnen", "gewinnt", "gewonnen", "gewann")},
    **{w: "dir:lost" for w in (
        "verlieren", "verliert", "verloren", "verlor")},
    **{w: "dir:may" for w in ("erlaubt", "erlauben")},
    **{w: "dir:forbidden" for w in (
        "verboten", "verbieten")},
    **{w: "unit:night" for w in ("nacht", "nachts")},
    **{w: "dir:summer" for w in ("sommer",)},
    **{w: "dir:men" for w in (
        "mann", "männer", "maenner")},
    **{w: "dir:women" for w in ("frau", "frauen")},
    **{w: "dir:kings" for w in (
        "könig", "koenig", "könige", "koenige")},
    **{w: "dir:queens" for w in (
        "königin", "koenigin", "königinnen")},
    **{w: "dir:high_de" for w in ("hoch", "hohe", "hoher")},
    **{w: "dir:low_de" for w in ("niedrig", "niedrige")},
    **{w: "dir:strong" for w in ("stark", "starke")},
    **{w: "dir:weak" for w in ("schwach", "schwache")},
    **{w: "dir:rich" for w in ("reich", "reiche")},
    **{w: "dir:healthy" for w in ("gesund", "gesunde")},
    **{w: "dir:sick" for w in ("krank", "kranke")},
    **{w: "dir:alive" for w in ("lebendig", "lebendige")},
    **{w: "dir:dead" for w in ("tot", "tote", "toten")},
    **{w: "dir:public" for w in (
        "öffentlich", "oeffentlich", "öffentliche")},
    **{w: "dir:private" for w in ("privat",)},
    **{w: "dir:possible" for w in (
        "möglich", "moeglich", "mögliche")},
    **{w: "dir:impossible" for w in (
        "unmöglich", "unmoeglich", "unmögliche")},
    **{w: "dir:safe" for w in ("sicher", "sichere")},
    **{w: "dir:dangerous" for w in (
        "gefährlich", "gefaehrlich", "gefährliche")},
    **{w: "dir:cheap" for w in ("billig", "billige")},
    **{w: "dir:expensive" for w in ("teuer", "teure")},
    **{w: "dir:loud" for w in ("laut", "laute")},
    **{w: "dir:quiet" for w in ("leise",)},
    **{w: "dir:dark" for w in ("dunkel", "dunkle")},
    **{w: "dir:dry" for w in ("trocken", "trockene")},
    **{w: "dir:wet" for w in ("nass", "nasse")},
    **{w: "dir:full" for w in ("voll", "volle")},
    **{w: "dir:empty" for w in ("leer", "leere")},
    **{w: "dir:ready" for w in ("fertig", "fertige")},
    **{w: "dir:unready" for w in ("unfertig",)},
    **{w: "dir:important" for w in ("wichtig", "wichtige")},
    **{w: "dir:unimportant" for w in ("unwichtig",)},
    **{w: "dir:first" for w in (
        "erster", "erste", "erstes", "ersten")},
    **{w: "dir:ordinal2" for w in (
        "zweiter", "zweite", "zweites", "zweiten")},
    **{w: "dir:ordinal3" for w in (
        "dritter", "dritte", "drittes", "dritten")},
    **{w: "dir:ordinal4" for w in (
        "vierter", "vierte", "viertes", "vierten")},
    **{w: "dir:ordinal5" for w in (
        "fifth", "пятый", "пятая", "пятое",
        "fünfter", "fuenfter", "fünfte")},
    **{w: "dir:ordinal6" for w in (
        "sixth", "шестой", "шестая", "шестое",
        "sechster", "sechste")},
    **{w: "dir:ordinal7" for w in (
        "seventh", "седьмой", "седьмая", "седьмое",
        "siebter", "siebte")},
    **{w: "dir:ordinal8" for w in (
        "eighth", "восьмой", "восьмая", "восьмое",
        "achter", "achte")},
    **{w: "dir:ordinal9" for w in (
        "ninth", "девятый", "девятая", "девятое",
        "neunter", "neunte")},
    **{w: "dir:ordinal10" for w in (
        "tenth", "десятый", "десятая", "десятое",
        "zehnter", "zehnte")},
    **{w: "dir:inside" for w in ("indoor", "indoors")},
    **{w: "dir:outside" for w in ("outdoor", "outdoors")},
    **{w: "dir:upstairs" for w in ("upstairs",)},
    **{w: "dir:downstairs" for w in ("downstairs",)},
    **{w: "dir:foreground" for w in ("foreground",)},
    **{w: "dir:background" for w in ("background",)},
    **{w: "dir:front" for w in (
        "передний", "передняя", "переднее")},
    **{w: "dir:back" for w in (
        "задний", "задняя", "заднее")},
    **{w: "dir:against" for w in ("против",)},
    **{w: "dir:average" for w in ("average", "среднее")},
    **{w: "dir:median" for w in (
        "median", "медиана", "медианы")},
    **{w: "dir:sum" for w in ("sum", "сумма", "суммы")},
    **{w: "dir:difference" for w in (
        "difference", "разность", "разности")},
    **{w: "dir:product" for w in (
        "product", "произведение", "произведения")},
    **{w: "dir:quotient" for w in (
        "quotient", "частное", "частного")},
    **{w: "dir:numerator" for w in (
        "numerator", "числитель", "числителя")},
    **{w: "dir:denominator" for w in (
        "denominator", "знаменатель", "знаменателя")},
    **{w: "dir:even" for w in (
        "even", "чётный", "чётная", "четный", "четная")},
    **{w: "dir:odd" for w in (
        "odd", "нечётный", "нечётная", "нечетный",
        "нечетная")},
    **{w: "dir:prime" for w in ("prime",)},
    **{w: "dir:composite" for w in (
        "composite", "составное", "составная")},
    **{w: "dir:acute" for w in (
        "acute", "острый", "острая", "острое")},
    **{w: "dir:obtuse" for w in (
        "obtuse", "тупой", "тупая", "тупое")},
    **{w: "dir:parallel" for w in (
        "parallel", "параллельный", "параллельная")},
    **{w: "dir:perpendicular" for w in (
        "perpendicular", "перпендикулярный",
        "перпендикулярная")},
    **{w: "dir:horizontal" for w in (
        "horizontal", "горизонтальный",
        "горизонтальная")},
    **{w: "dir:vertical" for w in (
        "vertical", "вертикальный", "вертикальная")},
    **{w: "dir:convex" for w in (
        "convex", "выпуклый", "выпуклая")},
    **{w: "dir:concave" for w in (
        "concave", "вогнутый", "вогнутая")},
    **{w: "dir:finite" for w in ("finite",)},
    **{w: "dir:infinite" for w in (
        "infinite", "бесконечный", "бесконечная")},
    **{w: "dir:discrete" for w in (
        "discrete", "дискретный", "дискретная")},
    **{w: "dir:continuous" for w in (
        "continuous", "непрерывный", "непрерывная")},
    **{w: "dir:random" for w in (
        "random", "случайный", "случайная")},
    **{w: "dir:deterministic" for w in (
        "deterministic", "детерминированный",
        "детерминированная")},
    **{w: "dir:synchronous" for w in (
        "synchronous", "синхронный", "синхронная")},
    **{w: "dir:asynchronous" for w in (
        "asynchronous", "асинхронный", "асинхронная")},
    **{w: "dir:frontend" for w in ("frontend",)},
    **{w: "dir:backend" for w in ("backend",)},
    **{w: "dir:senders" for w in (
        "отправитель", "отправителя")},
    **{w: "dir:receivers" for w in (
        "receiver", "получатель", "получателя")},
    **{w: "dir:authors" for w in ("автор", "автора")},
    **{w: "dir:readers" for w in ("читатель", "читателя")},
    **{w: "dir:subject" for w in (
        "subject", "субъект", "субъекта")},
    **{w: "dir:object" for w in (
        "object", "объект", "объекта")},
    **{w: "dir:active" for w in (
        "активный", "активная")},
    **{w: "dir:passive" for w in (
        "passive", "пассивный", "пассивная")},
    **{w: "dir:literal" for w in (
        "literal", "буквальный", "буквальная")},
    **{w: "dir:figurative" for w in (
        "figurative", "переносный", "переносная")},
    **{w: "dir:singular" for w in ("singular",)},
    **{w: "dir:plural" for w in (
        "plural", "множественное", "множественная")},
    **{w: "dir:masculine" for w in ("masculine",)},
    **{w: "dir:feminine" for w in ("feminine",)},

    **{w: "dir:client" for w in ("client", "клиент", "клиента")},
    **{w: "dir:server" for w in ("server", "сервер", "сервера")},
    **{w: "dir:input" for w in ("input", "ввод", "ввода")},
    **{w: "dir:output" for w in ("output", "вывод", "вывода")},
    # Thirteenth-wave axes (2026-12-16): taste, weather,
    # emotion/state, shapes, chemical elements, meals and
    # German season/daypart/taste/emotion/weather/shape
    # poles flipped silently: 94/176 probed flips CONFIRMED
    # in all three layers (sweet/sour, sunny/rainy,
    # angry/calm, triangle/rectangle, hydrogen/oxygen,
    # breakfast/dinner, süß/sauer, glücklich/traurig).
    # Ubiquitous clear stays unlabelled (cloudy alone
    # abstains); open instrument/genre nouns stay
    # unlabelled by design. Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary.
    **{w: "taste:sweet" for w in (
        "sweet", "сладкий", "сладкая", "сладкое", "сладкие",
        "süß", "süss", "suess", "süße", "süsse")},
    **{w: "taste:sour" for w in (
        "sour", "кислый", "кислая", "кислое", "кислые",
        "sauer", "saure")},
    **{w: "taste:bitter" for w in (
        "bitter", "горький", "горькая", "горькое",
        "горькие")},
    **{w: "taste:salty" for w in (
        "salty", "солёный", "солёная", "солёное",
        "соленый", "соленая", "соленое")},
    **{w: "taste:spicy" for w in ("spicy",)},
    **{w: "taste:mild" for w in ("mild", "milde")},
    **{w: "weather:sunny" for w in (
        "sunny", "солнечный", "солнечная", "солнечное",
        "sonnig", "sonnige")},
    **{w: "weather:rainy" for w in (
        "rainy", "дождливый", "дождливая", "дождливое",
        "regnerisch", "regnerische")},
    **{w: "weather:cloudy" for w in (
        "cloudy", "облачный", "облачная", "облачное",
        "bewölkt", "bewoelkt")},
    **{w: "weather:windy" for w in (
        "windy", "ветреный", "ветреная", "ветреное",
        "windig", "windige")},
    **{w: "weather:snowy" for w in (
        "snowy", "снежный", "снежная", "снежное")},
    **{w: "dir:angry" for w in (
        "angry", "сердитый", "сердитая", "сердитое",
        "wütend", "wuetend")},
    **{w: "dir:calm" for w in (
        "calm", "спокойный", "спокойная", "спокойное",
        "ruhig", "ruhige")},
    **{w: "dir:afraid" for w in ("afraid", "fearful")},
    **{w: "dir:confident" for w in ("confident",)},
    **{w: "dir:tired" for w in (
        "tired", "усталый", "усталая", "усталое",
        "müde", "muede")},
    **{w: "dir:energetic" for w in (
        "energetic", "бодрый", "бодрая", "бодрое")},
    **{w: "dir:cheerful" for w in (
        "cheerful", "весёлый", "весёлая", "весёлое",
        "веселый", "веселая", "веселое",
        "glücklich", "gluecklich", "glückliche")},
    **{w: "dir:sad" for w in (
        "печальный", "печальная", "печальное",
        "traurig", "traurige")},
    **{w: "shape:triangle" for w in (
        "triangle", "треугольник", "треугольника",
        "dreieck")},
    **{w: "shape:rectangle" for w in (
        "rectangle", "прямоугольник", "прямоугольника",
        "rechteck")},
    **{w: "shape:round" for w in (
        "круглый", "круглая", "круглое", "круглые")},
    **{w: "shape:square_adj" for w in (
        "квадратный", "квадратная", "квадратное",
        "квадратные")},
    **{w: "shape:circle_de" for w in ("kreis",)},
    **{w: "shape:square_de" for w in ("quadrat",)},
    **{w: "elem:hydrogen" for w in (
        "hydrogen", "водород", "водорода")},
    **{w: "elem:oxygen" for w in (
        "oxygen", "кислород", "кислорода")},
    **{w: "elem:carbon" for w in (
        "carbon", "углерод", "углерода")},
    **{w: "elem:nitrogen" for w in (
        "nitrogen", "азот", "азота")},
    **{w: "dir:spring_de" for w in ("frühling", "fruehling")},
    **{w: "dir:autumn_de" for w in ("herbst",)},
    **{w: "dir:morning_de" for w in ("morgen", "morgens")},
    **{w: "dir:evening_de" for w in ("abend", "abends")},
    **{w: "meal:breakfast" for w in (
        "breakfast", "завтрак", "завтрака", "frühstück",
        "fruehstueck")},
    **{w: "meal:lunch" for w in (
        "lunch", "обед", "обеда", "mittagessen")},
    **{w: "meal:dinner" for w in (
        "dinner", "ужин", "ужина", "abendessen")},
    **{w: "dir:hungry" for w in (
        "hungry", "голодный", "голодная", "голодное",
        "hungrig")},
    **{w: "dir:thirsty" for w in ("thirsty", "durstig")},
    **{w: "dir:married" for w in (
        "женатый", "женатая", "женатые")},
    **{w: "dir:single" for w in (
        "холостой", "холостая", "холостые")},
    # Fourteenth-wave axes (2026-12-16): base adjectives,
    # kinship extensions and German poles flipped silently:
    # 144/426 probed flips CONFIRMED in at least one layer
    # (raw/cooked, fresh/stale, ripe/unripe, sharp/blunt,
    # warm/cool, tall/long vs short, high/low, grandfather/
    # grandmother, uncle/aunt, heads/tails, certain/
    # uncertain, lawful/unlawful, noisy/silent, сырой/
    # варёный, высокий/низкий, дедушка/бабушка, wach/
    # schlafend, sichtbar/unsichtbar, mutter/vater, lang/
    # kurz, oft/selten, innen/außen). next/previous were
    # contrastive-only in the answer layer; tier-1 confirmed
    # the flip, so both dictionaries now label them.
    # Ubiquitous well/able/master/alt and deictics here/
    # there, up/down, near/far (hier/dort, nah/fern) stay
    # unlabelled; the labelled partner abstains the flip.
    # Synced between answer_verifier and verifier;
    # derivation shares the answer vocabulary.
    **{w: "dir:ill" for w in ("ill",)},
    **{w: "dir:raw" for w in (
        "raw", "сырой", "сырая", "сырое", "сырые",
        "roh", "rohe")},
    **{w: "dir:cooked" for w in (
        "cooked", "варёный", "варёная", "варёное",
        "вареный", "вареная", "gekocht", "gekochte")},
    **{w: "dir:fresh" for w in (
        "fresh", "свежий", "свежая", "свежее", "свежие",
        "frisch", "frische")},
    **{w: "dir:stale" for w in (
        "stale", "несвежий", "несвежая", "несвежее")},
    **{w: "dir:ripe" for w in (
        "ripe", "спелый", "спелая", "спелое", "спелые",
        "reif", "reife")},
    **{w: "dir:unripe" for w in (
        "unripe", "неспелый", "неспелая", "неспелое",
        "unreif", "unreife")},
    **{w: "dir:sharp" for w in (
        "sharp", "острый", "острая", "острое", "острые",
        "scharf", "scharfe")},
    **{w: "dir:blunt" for w in (
        "blunt", "тупой", "тупая", "тупое",
        "stumpf", "stumpfe")},
    **{w: "dir:warm" for w in (
        "warm", "warme", "тёплый", "тёплая", "тёплое",
        "теплый", "теплая", "теплое")},
    **{w: "dir:cool" for w in (
        "cool", "прохладный", "прохладная", "прохладное",
        "kühl", "kuehl", "kühle")},
    **{w: "dir:tall" for w in (
        "tall", "высокий", "высокая", "высокое", "высокие")},
    **{w: "dir:long" for w in (
        "long", "длинный", "длинная", "длинное", "длинные",
        "lang", "lange")},
    **{w: "dir:short" for w in (
        "short", "короткий", "короткая", "короткое",
        "короткие", "kurz", "kurze")},
    **{w: "dir:high" for w in ("high",)},
    **{w: "dir:low" for w in (
        "low", "низкий", "низкая", "низкое", "низкие")},
    **{w: "dir:next" for w in (
        "next", "следующий", "следующая", "следующее",
        "следующие", "nächster", "nächste", "nächstes",
        "naechster", "naechste")},
    **{w: "dir:previous" for w in (
        "previous", "предыдущий", "предыдущая",
        "предыдущее", "предыдущие", "vorheriger",
        "vorherige", "vorheriges")},
    **{w: "dir:grandfather" for w in (
        "grandfather", "дедушка", "дедушки",
        "großvater", "grossvater")},
    **{w: "dir:grandmother" for w in (
        "grandmother", "бабушка", "бабушки",
        "großmutter", "grossmutter")},
    **{w: "dir:uncle" for w in (
        "uncle", "дядя", "дяди", "onkel")},
    **{w: "dir:aunt" for w in (
        "aunt", "тётя", "тёти", "тетя", "тети", "tante")},
    **{w: "dir:nephew" for w in ("nephew",)},
    **{w: "dir:niece" for w in ("niece",)},
    **{w: "dir:hero" for w in ("hero",)},
    **{w: "dir:heroine" for w in ("heroine",)},
    **{w: "dir:waiter" for w in ("waiter",)},
    **{w: "dir:waitress" for w in ("waitress",)},
    **{w: "coin:heads" for w in ("heads",)},
    **{w: "coin:tails" for w in ("tails",)},
    **{w: "dir:bachelor" for w in ("bachelor",)},
    **{w: "dir:certain" for w in ("certain",)},
    **{w: "dir:uncertain" for w in ("uncertain",)},
    **{w: "dir:unable" for w in ("unable",)},
    **{w: "dir:lawful" for w in ("lawful",)},
    **{w: "dir:unlawful" for w in ("unlawful",)},
    **{w: "dir:harmless" for w in ("harmless",)},
    **{w: "dir:harmful" for w in ("harmful",)},
    **{w: "dir:noisy" for w in ("noisy",)},
    **{w: "dir:silent" for w in ("silent",)},
    **{w: "dir:available" for w in (
        "доступный", "доступная", "доступное", "доступные")},
    **{w: "dir:unavailable" for w in (
        "недоступный", "недоступная", "недоступное",
        "недоступные")},
    **{w: "dir:early" for w in (
        "ранний", "ранняя", "раннее", "ранние", "früh",
        "frueh")},
    **{w: "dir:late" for w in (
        "поздний", "поздняя", "позднее", "поздние",
        "spät", "spaet")},
    **{w: "dir:awake" for w in (
        "wach", "бодрствующий", "бодрствующая")},
    **{w: "dir:asleep" for w in (
        "schlafend", "спящий", "спящая")},
    **{w: "dir:present" for w in ("anwesend",)},
    **{w: "dir:absent" for w in ("abwesend",)},
    **{w: "dir:visible" for w in ("sichtbar",)},
    **{w: "dir:hidden" for w in ("unsichtbar",)},
    **{w: "dir:known" for w in ("bekannt", "bekannte")},
    **{w: "dir:unknown" for w in (
        "unbekannt", "unbekannte")},
    **{w: "dir:guilty" for w in ("schuldig",)},
    **{w: "dir:innocent" for w in ("unschuldig",)},
    **{w: "dir:temporary" for w in ("vorübergehend",)},
    **{w: "dir:permanent" for w in ("dauerhaft",)},
    **{w: "dir:clean" for w in ("sauber", "saubere")},
    **{w: "dir:dirty" for w in (
        "schmutzig", "schmutzige")},
    **{w: "dir:free" for w in ("frei", "freie")},
    **{w: "dir:occupied" for w in ("beschäftigt",)},
    **{w: "dir:soft" for w in ("weich", "weiche")},
    **{w: "dir:hard" for w in ("hart", "harte")},
    **{w: "dir:wide" for w in ("breit", "breite")},
    **{w: "dir:narrow" for w in ("schmal", "schmale")},
    **{w: "dir:heavy_de" for w in ("schwer", "schwere")},
    **{w: "dir:light_de" for w in ("leicht", "leichte")},
    **{w: "dir:easy_de" for w in ("einfach", "einfache")},
    **{w: "dir:difficult_de" for w in (
        "schwierig", "schwierige")},
    **{w: "dir:best" for w in ("bester", "beste")},
    **{w: "dir:worst" for w in (
        "schlechtester", "schlechteste")},
    **{w: "dir:often" for w in ("oft",)},
    **{w: "dir:rarely" for w in ("selten",)},
    **{w: "dir:inside" for w in ("innen",)},
    **{w: "dir:outside" for w in ("außen", "aussen")},
    **{w: "dir:mothers" for w in ("mutter",)},
    **{w: "dir:fathers" for w in ("vater",)},
    **{w: "dir:sons" for w in ("sohn",)},
    **{w: "dir:daughters" for w in ("tochter",)},
    **{w: "dir:brothers" for w in ("bruder",)},
    **{w: "dir:sisters" for w in ("schwester",)},
    **{w: "dir:husbands" for w in ("ehemann",)},
    **{w: "dir:wives" for w in ("ehefrau",)},
    **{w: "dir:deep" for w in ("tief", "tiefe")},
    **{w: "dir:shallow" for w in ("flach", "flache")},
    **{w: "dir:thick" for w in ("dick", "dicke")},
    **{w: "dir:thin" for w in ("dünn", "duenn", "dünne")},
    # Fifteenth-wave axes (2026-12-16): role/status/mode
    # poles flipped silently: 76/228 probed flips CONFIRMED
    # in at least one layer (manual/automatic, analog/
    # digital, wired/wireless, official/unofficial,
    # primary/secondary, tame/wild, human/animal/plant,
    # winner/loser, victim/attacker, guest/host, ручной/
    # автоматический, домашний/дикий, покупатель/продавец,
    # победитель/проигравший, гость/хозяин, работодатель/
    # работник, verheiratet/ledig, manuell/automatisch,
    # freiwillig/pflichtig, männlich/weiblich, lehrer/
    # schüler, käufer/verkäufer, gast/gastgeber, gewinner/
    # verlierer, dawn/dusk, sunrise/sunset, рассвет/закат,
    # sonnenaufgang/sonnenuntergang, приезд/отъезд,
    # eingang/ausgang, ankunft/abfahrt, geburt/tod, frage/
    # antwort, ursache/wirkung). Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary.
    **{w: "dir:manual" for w in (
        "manual", "ручной", "ручная", "ручное", "ручные",
        "manuell", "manuelle")},
    **{w: "dir:automatic" for w in (
        "automatic", "автоматический", "автоматическая",
        "автоматическое", "автоматические", "automatisch",
        "automatische")},
    **{w: "dir:analog" for w in (
        "analog", "аналоговый", "аналоговая", "аналоговое")},
    **{w: "dir:digital" for w in (
        "digital", "цифровой", "цифровая", "цифровое",
        "цифровые")},
    **{w: "dir:wired" for w in ("wired",)},
    **{w: "dir:wireless" for w in ("wireless",)},
    **{w: "dir:official" for w in ("official",)},
    **{w: "dir:unofficial" for w in ("unofficial",)},
    **{w: "dir:primary" for w in ("primary",)},
    **{w: "dir:secondary" for w in ("secondary",)},
    **{w: "dir:tame" for w in (
        "tame", "домашний", "домашняя", "домашнее",
        "домашние")},
    **{w: "dir:wild" for w in (
        "wild", "дикий", "дикая", "дикое", "дикие")},
    **{w: "dir:human" for w in ("human", "humans")},
    **{w: "dir:animal" for w in ("animal", "animals")},
    **{w: "dir:plant" for w in ("plant", "plants")},
    **{w: "dir:winner" for w in (
        "winner", "winners", "победитель", "победителя",
        "победители", "gewinner")},
    **{w: "dir:loser" for w in (
        "loser", "losers", "проигравший", "проигравшая",
        "проигравшие", "verlierer")},
    **{w: "dir:victim" for w in ("victim", "victims")},
    **{w: "dir:attacker" for w in ("attacker", "attackers")},
    **{w: "dir:guest" for w in (
        "guest", "guests", "гость", "гостя", "гости",
        "gast")},
    **{w: "dir:host" for w in (
        "host", "hosts", "хозяин", "хозяина", "хозяева",
        "gastgeber")},
    **{w: "dir:buyer" for w in (
        "покупатель", "покупателя", "покупатели",
        "käufer", "kaeufer")},
    **{w: "dir:seller" for w in (
        "продавец", "продавца", "продавцы", "verkäufer",
        "verkaeufer")},
    **{w: "dir:employer" for w in (
        "работодатель", "работодателя", "работодатели")},
    **{w: "dir:employee" for w in (
        "работник", "работника", "работники")},
    **{w: "dir:married" for w in (
        "женатый", "женатая", "женатые", "verheiratet",
        "verheiratete")},
    **{w: "dir:single" for w in (
        "холостой", "холостая", "холостые", "ledig",
        "ledige")},
    **{w: "dir:voluntary" for w in (
        "freiwillig", "freiwillige")},
    **{w: "dir:mandatory" for w in ("pflichtig",)},
    **{w: "dir:male" for w in (
        "männlich", "maennlich", "männliche")},
    **{w: "dir:female" for w in ("weiblich", "weibliche")},
    **{w: "dir:teacher" for w in ("lehrer",)},
    **{w: "dir:student" for w in ("schüler", "schueler")},
    **{w: "dir:dawn" for w in (
        "dawn", "рассвет", "рассвета", "восход",
        "восхода", "sonnenaufgang")},
    **{w: "dir:dusk" for w in (
        "dusk", "закат", "заката", "sonnenuntergang")},
    **{w: "dir:sunrise" for w in ("sunrise",)},
    **{w: "dir:sunset" for w in ("sunset",)},
    **{w: "dir:arrival" for w in (
        "приезд", "приезда", "ankunft")},
    **{w: "dir:departure" for w in (
        "отъезд", "отъезда", "abfahrt")},
    **{w: "dir:entrance" for w in ("eingang",)},
    **{w: "dir:exit" for w in ("ausgang",)},
    **{w: "dir:birth" for w in ("geburt",)},
    **{w: "dir:death" for w in ("tod",)},
    **{w: "dir:question" for w in ("frage",)},
    **{w: "dir:cause" for w in ("ursache",)},
    **{w: "dir:effect" for w in ("wirkung",)},
    # Sixteenth-wave axes (2026-12-16): stability/friend/
    # success poles flipped silently: 176/214 probed flips
    # CONFIRMED in at least one layer (stable/unstable,
    # regular/irregular, superior/inferior, top/bottom,
    # forward/backward, national/international, debit/
    # credit, asset/liability, customer/vendor, emperor/
    # empress, heaven/hell, angel/demon, attack/defense,
    # friend/enemy, joy/sorrow, happiness/sadness,
    # pleasure/pain, hope/despair, success/failure, fact/
    # opinion, reality/fantasy, weekday/weekend, island/
    # mainland, busy/idle, frozen/melted, accurate/
    # inaccurate, similar/dissimilar, equal/unequal,
    # together/alone, immigration/emigration, revenue/
    # cost and RU/DE equivalents). Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary. Ubiquitous poles stay unlabelled
    # (fact, hope, revenue, credit/кредит, normal,
    # ordinary, similar/похожий/ähnlich, точный/genau,
    # gleich, busy, together/вместе, обычный, один,
    # life/leben/жизнь); the labelled partner abstains
    # the flip both ways.
    **{w: "dir:stable" for w in (
        "stable", "стабильный", "стабильная", "стабильные",
        "stabil", "stabile")},
    **{w: "dir:unstable" for w in (
        "unstable", "нестабильный", "нестабильная",
        "нестабильные", "instabil", "instabile")},
    **{w: "dir:irregular" for w in (
        "irregular", "unregelmäßig", "unregelmässig",
        "unregelmäßige")},
    **{w: "dir:abnormal" for w in ("abnormal",)},
    **{w: "dir:unusual" for w in (
        "extraordinary", "необычный", "необычная",
        "необычные")},
    **{w: "dir:superior" for w in ("superior",)},
    **{w: "dir:inferior" for w in ("inferior",)},
    **{w: "dir:above" for w in ("top", "верх", "верха")},
    **{w: "dir:below" for w in ("bottom", "низ", "низа")},
    **{w: "dir:forward" for w in (
        "forward", "forwards", "вперёд", "вперед",
        "vorwärts", "vorwaerts")},
    **{w: "dir:backward" for w in (
        "backward", "backwards", "назад", "rückwärts",
        "rueckwaerts")},
    **{w: "dir:local" for w in ("lokal", "lokale")},
    **{w: "dir:global" for w in (
        "global", "глобальный", "глобальная",
        "глобальные", "globale")},
    **{w: "dir:national" for w in (
        "national", "национальный", "национальная",
        "национальные", "nationale")},
    **{w: "dir:international" for w in (
        "international", "международный",
        "международная", "международные",
        "internationale")},
    **{w: "dir:debit" for w in ("debit", "дебет", "дебета")},
    **{w: "dir:asset" for w in (
        "asset", "assets", "актив", "актива", "активы")},
    **{w: "dir:liability" for w in (
        "liability", "liabilities", "пассив", "пассива",
        "пассивы")},
    **{w: "dir:withdrawal" for w in (
        "withdrawal", "withdrawals", "withdrawn")},
    **{w: "dir:buyer" for w in (
        "customer", "customers", "клиент", "клиента",
        "клиенты", "kunde", "kunden")},
    **{w: "dir:seller" for w in ("vendor", "vendors")},
    **{w: "dir:emperor" for w in (
        "emperor", "emperors", "император", "императора",
        "императоры", "kaiser")},
    **{w: "dir:empress" for w in (
        "empress", "императрица", "императрицы",
        "kaiserin")},
    **{w: "dir:heaven" for w in (
        "heaven", "рай", "рая", "himmel")},
    **{w: "dir:hell" for w in (
        "hell", "ад", "ада", "hölle", "hoelle")},
    **{w: "dir:angel" for w in (
        "angel", "angels", "ангел", "ангела", "ангелы",
        "engel")},
    **{w: "dir:demon" for w in (
        "demon", "demons", "демон", "демона", "демоны",
        "dämon", "daemon")},
    **{w: "dir:attack" for w in (
        "attack", "attacks", "атака", "атаки", "angriff")},
    **{w: "dir:defense" for w in (
        "defense", "defence", "оборона", "обороны",
        "verteidigung")},
    **{w: "dir:friend" for w in (
        "friend", "friends", "друг", "друга", "друзья",
        "freund", "freunde")},
    **{w: "dir:enemy" for w in (
        "enemy", "enemies", "враг", "врага", "враги",
        "feind", "feinde")},
    **{w: "dir:joy" for w in (
        "joy", "радость", "радости", "freude")},
    **{w: "dir:sorrow" for w in (
        "sorrow", "печаль", "печали", "trauer")},
    **{w: "dir:happiness" for w in (
        "happiness", "счастье", "счастья", "glück",
        "glueck")},
    **{w: "dir:sadness" for w in (
        "sadness", "несчастье", "несчастья", "unglück",
        "unglueck")},
    **{w: "dir:pleasure" for w in (
        "pleasure", "удовольствие", "удовольствия",
        "vergnügen", "vergnuegen")},
    **{w: "dir:pain" for w in (
        "pain", "боль", "боли", "schmerz")},
    **{w: "dir:despair" for w in (
        "despair", "отчаяние", "отчаяния",
        "verzweiflung")},
    **{w: "dir:success" for w in (
        "success", "успех", "успеха", "успехи", "erfolg")},
    **{w: "dir:failure" for w in (
        "failure", "failures", "неудача", "неудачи",
        "misserfolg")},
    **{w: "dir:opinion" for w in (
        "opinion", "opinions", "мнение", "мнения",
        "meinung")},
    **{w: "dir:reality" for w in (
        "reality", "реальность", "реальности",
        "wirklichkeit")},
    **{w: "dir:fantasy" for w in (
        "fantasy", "фантазия", "фантазии", "fantasie")},
    **{w: "dir:weekday" for w in (
        "weekday", "weekdays", "будний", "будние",
        "werktag")},
    **{w: "dir:weekend" for w in (
        "weekend", "weekends", "выходной", "выходные",
        "wochenende")},
    **{w: "dir:island" for w in (
        "island", "islands", "остров", "острова",
        "insel")},
    **{w: "dir:mainland" for w in (
        "mainland", "материк", "материка", "festland")},
    **{w: "dir:divorced" for w in (
        "divorced", "разведённый", "разведенный",
        "разведённая", "разведенная", "разведённые",
        "geschieden", "geschiedene")},
    **{w: "dir:free" for w in ("idle", "vacant")},
    **{w: "dir:frozen" for w in (
        "frozen", "замороженный", "замороженная",
        "замороженные", "gefroren", "gefrorene")},
    **{w: "dir:melted" for w in (
        "melted", "растаявший", "растаявшая",
        "растаявшие", "geschmolzen", "geschmolzene")},
    **{w: "dir:accurate" for w in ("accurate",)},
    **{w: "dir:inaccurate" for w in (
        "inaccurate", "неточный", "неточная",
        "неточные", "ungenau", "ungenaue")},
    **{w: "dir:identical" for w in (
        "identical", "одинаковый", "одинаковая",
        "одинаковые")},
    **{w: "dir:dissimilar" for w in (
        "dissimilar", "непохожий", "непохожая",
        "непохожие", "unähnlich", "unaehnlich")},
    **{w: "dir:equal" for w in (
        "equal", "равный", "равная", "равные")},
    **{w: "dir:unequal" for w in (
        "unequal", "неравный", "неравная", "неравные")},
    **{w: "dir:different" for w in ("разный", "разная",
        "разные", "verschieden", "verschiedene")},
    **{w: "dir:alone" for w in ("alone", "поодиночке")},
    **{w: "dir:single" for w in ("einzeln", "einzelne")},
    **{w: "dir:multiple" for w in (
        "multiple", "множество", "множества", "mehrfach",
        "mehrfache")},
    **{w: "dir:immigration" for w in (
        "immigration", "иммиграция", "иммиграции",
        "einwanderung")},
    **{w: "dir:emigration" for w in (
        "emigration", "эмиграция", "эмиграции",
        "auswanderung")},
    **{w: "dir:income" for w in ("einnahme", "einnahmen")},
    **{w: "dir:expense" for w in (
        "cost", "costs", "ausgabe", "ausgaben")},
    # Seventeenth-wave axes (2026-12-16): nature/polity/
    # economy/law poles flipped silently: 130/214 probed
    # flips CONFIRMED in at least one layer (predator/prey,
    # acid/alkaline, democracy/dictatorship, monarchy/
    # republic, capitalism/socialism, liberal/conservative,
    # civilian/military, coastal/inland, supply/demand,
    # inflation/deflation, surplus/deficit, wholesale/
    # retail, borrower/lender, creditor/debtor, plaintiff/
    # defendant, sacred/profane, antibody/antigen, vaccine/
    # virus, tropical/polar, volcano/glacier, desert/oasis,
    # river/lake, mountain/valley, forest/steppe, ocean/
    # continent and RU/DE equivalents). Synced between
    # answer_verifier and verifier; derivation shares the
    # answer vocabulary. Ubiquitous poles stay unlabelled
    # (host, virus, desert, river, mountain, forest, ocean,
    # предложение, военный, разрешённый, heilig); the
    # labelled partner abstains the flip both ways.
    **{w: "dir:predator" for w in (
        "predator", "predators", "хищник", "хищника",
        "хищники", "räuber", "raeuber")},
    **{w: "dir:prey" for w in (
        "prey", "добыча", "добычи", "beute")},
    **{w: "dir:parasite" for w in (
        "parasite", "parasites", "паразит", "паразита",
        "паразиты", "parasit", "parasiten")},
    **{w: "dir:acid" for w in (
        "acid", "acids", "кислота", "кислоты", "säure",
        "saeure")},
    **{w: "dir:alkaline" for w in (
        "alkaline", "щёлочь", "щелочь", "щёлочи", "щелочи",
        "lauge")},
    **{w: "dir:democracy" for w in (
        "democracy", "демократия", "демократии",
        "demokratie")},
    **{w: "dir:dictatorship" for w in (
        "dictatorship", "диктатура", "диктатуры",
        "diktatur")},
    **{w: "dir:monarchy" for w in (
        "monarchy", "монархия", "монархии", "monarchie")},
    **{w: "dir:republic" for w in (
        "republic", "республика", "республики", "republik")},
    **{w: "dir:capitalism" for w in (
        "capitalism", "капитализм", "капитализма",
        "kapitalismus")},
    **{w: "dir:socialism" for w in (
        "socialism", "социализм", "социализма",
        "sozialismus")},
    **{w: "dir:liberal" for w in ("liberal", "liberals")},
    **{w: "dir:conservative" for w in (
        "conservative", "conservatives")},
    **{w: "dir:civilian" for w in (
        "civilian", "civilians", "гражданский",
        "гражданская", "гражданские", "zivil", "zivile")},
    **{w: "dir:military" for w in ("militärisch",)},
    **{w: "dir:coastal" for w in ("coastal",)},
    **{w: "dir:inland" for w in ("inland",)},
    **{w: "dir:demand" for w in (
        "demand", "спрос", "спроса", "nachfrage")},
    **{w: "dir:supply" for w in ("supply",)},
    **{w: "dir:inflation" for w in (
        "inflation", "инфляция", "инфляции")},
    **{w: "dir:deflation" for w in (
        "deflation", "дефляция", "дефляции")},
    **{w: "dir:surplus" for w in (
        "surplus", "излишек", "излишка", "überschuss",
        "ueberschuss")},
    **{w: "dir:deficit" for w in (
        "deficit", "дефицит", "дефицита", "defizit")},
    **{w: "dir:wholesale" for w in ("wholesale",)},
    **{w: "dir:retail" for w in ("retail",)},
    **{w: "dir:borrower" for w in (
        "borrower", "borrowers", "заёмщик", "заемщик",
        "заёмщика", "заемщика", "schuldner")},
    **{w: "dir:lender" for w in (
        "lender", "lenders", "кредитор", "кредитора",
        "кредиторы", "gläubiger", "glaeubiger")},
    **{w: "dir:creditor" for w in ("creditor", "creditors")},
    **{w: "dir:debtor" for w in ("debtor", "debtors")},
    **{w: "dir:plaintiff" for w in (
        "plaintiff", "plaintiffs", "истец", "истца",
        "истцы", "kläger", "klaeger")},
    **{w: "dir:defendant" for w in (
        "defendant", "defendants", "ответчик", "ответчика",
        "ответчики", "beklagter", "beklagte")},
    **{w: "dir:sacred" for w in (
        "sacred", "священный", "священная", "священные")},
    **{w: "dir:profane" for w in (
        "profane", "мирской", "мирская", "мирские",
        "weltlich", "weltliche")},
    **{w: "dir:antibody" for w in ("antibody", "antibodies")},
    **{w: "dir:antigen" for w in ("antigen", "antigens")},
    **{w: "dir:vaccine" for w in ("vaccine", "vaccines")},
    **{w: "dir:tropical" for w in ("tropical",)},
    **{w: "dir:polar" for w in ("polar",)},
    **{w: "dir:volcano" for w in (
        "volcano", "volcanoes", "вулкан", "вулкана",
        "вулканы", "vulkan", "vulkane")},
    **{w: "dir:glacier" for w in (
        "glacier", "glaciers", "ледник", "ледника",
        "ледники", "gletscher")},
    **{w: "dir:oasis" for w in (
        "oasis", "оазис", "оазиса", "оазисы", "oase")},
    **{w: "dir:lake" for w in (
        "lake", "lakes", "озеро", "озера")},
    **{w: "dir:valley" for w in (
        "valley", "valleys", "долина", "долины", "tal")},
    **{w: "dir:steppe" for w in (
        "steppe", "степь", "степи")},
    **{w: "dir:continent" for w in (
        "continent", "continents", "континент",
        "континента", "континенты", "kontinent")},
    **{w: "dir:majority" for w in ("mehrheit",)},
    **{w: "dir:minority" for w in ("minderheit",)},
    **{w: "dir:urban" for w in ("städtisch", "staedtisch")},
    **{w: "dir:rural" for w in ("ländlich", "laendlich")},
    **{w: "dir:profit" for w in ("gewinn",)},
    **{w: "dir:loss" for w in ("verlust",)},
    **{w: "dir:employer" for w in ("arbeitgeber",)},
    **{w: "dir:employee" for w in ("arbeitnehmer",)},
    **{w: "dir:landlord" for w in (
        "арендодатель", "арендодателя", "vermieter")},
    **{w: "dir:tenant" for w in (
        "арендатор", "арендатора", "mieter")},
    **{w: "dir:forbidden" for w in (
        "запрещённый", "запрещенный", "запрещённая",
        "запрещенная", "запрещённые", "запрещенные")},
    # Eighteenth-wave axes (2026-12-16): health/role/tech/
    # energy poles flipped silently: 70/156 probed flips
    # CONFIRMED in all three layers (sober/drunk,
    # vaccinated/unvaccinated, infected/immune, benign/
    # malignant, systolic/diastolic, artery/vein,
    # graduate/undergraduate, driver/passenger, takeoff/
    # landing, software/hardware, encryption/decryption,
    # solar/nuclear, renewable/fossil, drought/flood,
    # childhood/adulthood, friendship/rivalry and RU/DE
    # equivalents; sieg/niederlage lacked the won/lost
    # labels). Synced between answer_verifier and
    # verifier; derivation shares the answer vocabulary.
    # Open nouns from the probe (bridge/tunnel, muscle/
    # bone, exam/holiday, lecture/seminar, highway/
    # sidewalk, harbor/airport, diamond/coal, paper/
    # cardboard) stay unlabelled by design.
    **{w: "dir:sober" for w in (
        "sober", "трезвый", "трезвая", "трезвые",
        "nüchtern", "nuechtern")},
    **{w: "dir:drunk" for w in (
        "drunk", "пьяный", "пьяная", "пьяные",
        "betrunken")},
    **{w: "dir:vaccinated" for w in (
        "vaccinated", "привитый", "привитая", "привитые",
        "geimpft", "geimpfte")},
    **{w: "dir:unvaccinated" for w in (
        "unvaccinated", "непривитый", "непривитая",
        "непривитые", "ungeimpft", "ungeimpfte")},
    **{w: "dir:infected" for w in (
        "infected", "заражённый", "зараженный",
        "заражённая", "зараженная", "заражённые",
        "зараженные", "infiziert", "infizierte")},
    **{w: "dir:immune" for w in (
        "immune", "иммунный", "иммунная", "иммунные",
        "immun", "immune")},
    **{w: "dir:benign" for w in (
        "benign", "доброкачественный",
        "доброкачественная", "доброкачественные",
        "gutartig", "gutartige")},
    **{w: "dir:malignant" for w in (
        "malignant", "злокачественный",
        "злокачественная", "злокачественные",
        "bösartig", "boesartig", "bösartige",
        "boesartige")},
    **{w: "dir:systolic" for w in (
        "systolic", "систолический", "систолическая",
        "систолические", "systolisch", "systolische")},
    **{w: "dir:diastolic" for w in (
        "diastolic", "диастолический",
        "диастолическая", "диастолические",
        "diastolisch", "diastolische")},
    **{w: "dir:artery" for w in (
        "artery", "arteries", "артерия", "артерии",
        "arterie", "arterien")},
    **{w: "dir:vein" for w in (
        "vein", "veins", "вена", "вены", "vene",
        "venen")},
    **{w: "dir:graduate" for w in (
        "graduate", "graduates", "выпускник",
        "выпускники", "absolvent", "absolventen")},
    **{w: "dir:undergraduate" for w in (
        "undergraduate", "undergraduates", "студент",
        "студенты", "bachelorstudent")},
    **{w: "dir:driver" for w in (
        "driver", "drivers", "водитель", "водителя",
        "водители", "fahrer")},
    **{w: "dir:passenger" for w in (
        "passenger", "passengers", "пассажир",
        "пассажира", "пассажиры", "passagier",
        "passagiere")},
    **{w: "dir:takeoff" for w in (
        "takeoff", "взлёт", "взлет", "взлёта", "взлета")},
    **{w: "dir:landing" for w in (
        "landing", "landings", "посадка", "посадки",
        "landung", "landungen")},
    **{w: "dir:software" for w in ("software",)},
    **{w: "dir:hardware" for w in ("hardware",)},
    **{w: "dir:encryption" for w in (
        "encryption", "шифрование", "шифрования",
        "verschlüsselung", "verschluesselung")},
    **{w: "dir:decryption" for w in (
        "decryption", "расшифровка", "расшифровки",
        "entschlüsselung", "entschluesselung")},
    **{w: "dir:solar" for w in ("solar",)},
    **{w: "dir:nuclear" for w in (
        "nuclear", "ядерный", "ядерная", "ядерные",
        "atomar", "atomare")},
    **{w: "dir:renewable" for w in (
        "renewable", "возобновляемый",
        "возобновляемая", "возобновляемые",
        "erneuerbar", "erneuerbare")},
    **{w: "dir:fossil" for w in (
        "fossil", "ископаемый", "ископаемая",
        "ископаемые")},
    **{w: "dir:drought" for w in (
        "drought", "droughts", "засуха", "засухи",
        "dürre", "duerre")},
    **{w: "dir:flood" for w in (
        "flood", "floods", "наводнение", "наводнения",
        "hochwasser")},
    **{w: "dir:childhood" for w in (
        "childhood", "детство", "детства", "kindheit")},
    **{w: "dir:adulthood" for w in (
        "adulthood", "зрелость", "зрелости",
        "erwachsenenalter")},
    **{w: "dir:friendship" for w in (
        "friendship", "дружба", "дружбы",
        "freundschaft")},
    **{w: "dir:rivalry" for w in (
        "rivalry", "соперничество", "соперничества",
        "rivalität", "rivalitaet")},
    **{w: "dir:won" for w in ("sieg",)},
    **{w: "dir:lost" for w in ("niederlage",)},
    # Attribute words are content, not interchangeable noise:
    # "funding 100" confirmed on "budget/dated 100" and "dated 2026"
    # on "funding 2026" while alpha+number carried the claim
    # (2026-12-16).  Own poles: a swap, an invented or a dropped
    # attribute mismatches; the same word both sides confirms and a
    # funding operand stays exact (dir: labels do not block it).
    **{w: "dir:funding" for w in ("funding", "funded")},
    **{w: "dir:dated" for w in ("dated",)},
    **{w: "dir:definitive" for w in ("definitive",)},
}
_QUALIFIER_WORDS.update(_DIRECTION_WORDS)
_SCALES = (("тыс", "scale_k"), ("миллион", "scale_m"),
           ("миллиард", "scale_b"), ("thousand", "scale_k"),
           ("million", "scale_m"), ("billion", "scale_b"))
# Sentence ends, keeping the delimiter so a question stays a question.
# Dots between digits (3.14, 15.12.2026) are part of the number.
# A dot between word characters is inside a token ("A.B.C.D", "2.5.1",
# "3.14"), not a sentence end; "Dr. Mira" still splits (dot + space).
_SENTENCE_SPLIT = re.compile(
    r"((?<!\w)\.+|\.+(?!\w)|[!?…\n]+)")
# Only a capital initial marks a name: a lowercase English word
# ("the warehouse holds 12 bolts") is prose, not a proper name to
# check against the evidence (Codex, 2026-12-15).
_CAPITALISED = re.compile(
    r"(?<!\w)[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]+"
    r"(?:-[A-ZА-ЯЁ][A-Za-zА-Яа-яЁё]+)*(?!\w)")
# Contrastive modifiers distinguish one entity from another: "первого
# автора 450" is not supported by "второго автора 450" even though the
# topic anchors match (BE, 2026-12-15). Every such word in the answer
# clause must stem-match the evidence clause stating the number.
_CONTRASTIVE_PREFIXES = (
    "перв", "втор", "трет", "четвёрт", "четверт", "пяты", "пятог",
    "пятой", "пятую", "пятых", "шесты", "шестог", "шестой", "шестую",
    "шестых", "седьм", "восьм", "девят", "десяты", "десятог",
    "десятой", "десятую", "десятых", "последн", "друг", "иног",
    "иной", "прежн", "новы", "новог", "новой", "новую", "новых",
    "стары", "старш", "старого", "старой", "старую", "старых",
    "младш", "левы", "левог", "левом", "левой", "левую", "правы",
    "правог", "правом", "правой", "правую", "верхн",
    "нижн", "внутренн", "внешн", "главн", "следующ", "предыдущ",
    "текущ", "бывш", "first", "second", "third", "last", "other",
    "previous", "next", "former", "current")
# Common sentence starters are not names; anything else capitalised at
# sentence start is checked against the evidence like a mid-sentence
# name, so "Берлин — город, в каноне 450" cannot ride on Hamburg
# evidence (BF, 2026-12-15). A false abstention is honest UNKNOWN.
_SENTENCE_STARTERS = frozenset(
    "сегодня завтра вчера сейчас теперь потом затем сначала далее наконец "
    "раньше ранее прежде всего итого примерно около почти ровно точно "
    "да нет он она они мы вы ты его её их мой твой наш ваш свой "
    "однако поэтому например кстати вообще конечно вероятно возможно "
    "наверное вот это эта этот эти такой такая каждый любая любой "
    "все всё оба обе сам сама если когда пока чтобы хотя тоже также "
    "уже ещё еще только даже ведь именно просто total today tomorrow "
    "yesterday now then however therefore example the this that "
    "there here".split())
_ANCHOR_WINDOW = 6  # tokens either side of the evidence number
# Symmetric with the evidence window: an attribute can precede the
# entity, copula and currency ("the price of Mongolia II is $18742"),
# and a 4-token answer window dropped "price" while keeping the name,
# so budget evidence confirmed a price claim (Duet stress residual).
_ANSWER_WINDOW = 6  # tokens either side of the answer number
# Clause boundaries: an anchor in the next clause ("Влажность 12%,
# скидка неизвестна") states a different fact. Dots/commas between
# digits (3.14, 15.12.2026) are part of the number, not boundaries.
# An em dash is NOT a boundary: "Ответов — 450" and "во второй — 7"
# put the number at the end of its clause, and splitting on the dash
# isolated it from every anchor, so even verbatim evidence abstained
# (BJ/BM, 2026-12-15). Semicolons/commas still separate facts.
_CLAUSE_SPLIT = re.compile(
    r"(?<!\w)\.|\.(?!\w)|[!?;,\n]+"
    r"|\s+(?:и|а|но|and|or|but)\s+")
# Single letters that are grammar, not entities: "в 2025 году" states
# no project В. Any other lone letter in a number's clause ("проекта
# B — 12") names the entity and must appear in the evidence clause.
_SINGLE_LETTER_GRAMMAR = frozenset("вскуоаяг") | frozenset("ai")


def _isinstance_safe(value, types) -> bool:
    # isinstance consults __class__, so a hostile property raising
    # KeyboardInterrupt/SystemExit/custom BaseException escaped
    # verify_against_evidence verbatim with its secret (2026-12-17
    # probe: answer, evidence and extract_claims, 12/12). Sync pure
    # classification, no await point: a forged BaseException is just
    # "not that type", i.e. the documented ValueError abstention
    # (UNKNOWN upstream). Same mirror as core.derivation_verifier.
    try:
        return isinstance(value, types)
    except BaseException:
        return False


def _as_text(value: str | None, name: str) -> str:
    """Text boundary: None is empty, anything non-str abstains.

    A dirty caller type (int/list/bytes/bool) used to crash with
    AttributeError/TypeError instead of the documented ValueError
    abstention, so a direct caller could fall where the background
    runner would have recorded UNKNOWN (2026-12-15).
    """
    if value is None:
        return ""
    if not _isinstance_safe(value, str):
        raise ValueError(f"{name} must be text, got {safe_type_name(value)}")
    try:
        # Plain copy from the stored characters: a str subclass whose
        # splitlines()/strip()/translate() invent "Alpha is 2" over
        # stored "Alpha is 3" confirmed a claim the evidence never
        # stated, and a stateful/spoofed __class__ passing the check
        # above then crashed downstream with a raw TypeError
        # (2026-12-17 probe). Base-class reads cannot lie; a flip
        # between check and read is "not text", an honest abstention.
        return str.__getitem__(value, slice(None))
    except TypeError:
        raise ValueError(
            f"{name} must be text, got {safe_type_name(value)}") from None


# Invisible glyphs: format/private-use/unassigned/surrogate/enclosing
# categories (Me splits "n<enclosing>ot" the same way, 2026-12-15),
# blank-width glyphs that render as nothing, and variation selectors.
# Stripping them joins "н<invisible>е" back into the negation the reader
# sees; keeping them split qualifier words past every label check while
# the rendered text stayed identical (2026-12-15). The nine Mc viramas /
# musical stems render as nothing on a Latin/Cyrillic base yet split
# "n<virama>ot" the same way, so a positive claim confirmed against
# negated evidence through both the literal and derivation verifiers
# (2026-12-16); visible Mc vowel signs (U+093E) stay legal. The BMP
# table is built once at import (~15 ms); a hint regex keeps clean text
# on the fast path, and astral characters are category-checked
# individually only when the hint fired.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils
_INVISIBLE_TABLE = {
    cp: None for cp in range(0x10000)
    if unicodedata.category(chr(cp)) in ("Cf", "Cn", "Co", "Cs", "Me")}
# Mongolian FVS (Mn, default-ignorable) hid "n<FVS>ot" the same way
# (2026-12-16); hint regex is built from this table, so it follows.
# Khitan filler U+16FE4 (Mn), Egyptian blanks / null notehead and
# Egyptian modifiers are astral and live in _ASTRAL_BLANKS below
# (2026-12-16); lost signs 13443-13446 stay visible.
# Overlay strokes (combining solidus/vertical-line, U+0337/U+0338/
# U+20D2/U+20D3/U+20E5) strike through the letter they sit on:
# "n\u0338ot 450" read as a negation to the eye but tokenised as a
# plain neighbour, so "450" confirmed against it (2026-12-16).
# Stripping the stroke restores the word the reader sees, on both
# sides alike.
for _ch in ("\u034f\u115f\u1160\u17b4\u17b5\u180b\u180c\u180d\u180f"
            "\u2800\u303f\u3164\uffa0\ufffc\u0337\u0338\u20d2\u20d3\u20e5"):
    _INVISIBLE_TABLE[ord(_ch)] = None
for _ch in _MC_VIRAMAS:
    if ord(_ch) < 0x10000:
        _INVISIBLE_TABLE[ord(_ch)] = None
for _cp in range(0xFE00, 0xFE10):
    _INVISIBLE_TABLE[_cp] = None


_ASTRAL_BLANKS = frozenset(
    "\U00013440\U00013441\U00013442\U0001d159\U00016fe4"
    "\U00013447\U00013448\U00013449\U0001344a\U0001344b\U0001344c"
    "\U0001344d\U0001344e\U0001344f\U00013450\U00013451\U00013452"
    "\U00013453\U00013454\U00013455")


def _bmp_ranges() -> str:
    points = sorted(_INVISIBLE_TABLE)
    ranges, start, prev = [], points[0], points[0]
    for cp in points[1:]:
        if cp != prev + 1:
            ranges.append((start, prev))
            start = cp
        prev = cp
    ranges.append((start, prev))
    return "".join(
        f"\\u{lo:04x}" if lo == hi else f"\\u{lo:04x}-\\u{hi:04x}"
        for lo, hi in ranges)


_INVISIBLE_HINT = re.compile(
    "[" + _bmp_ranges()
    # Astral invisibles: tags/variation selectors, private use, and
    # everything past the last assigned CJK block (unassigned there).
    + "\U000e0000-\U000e01ef\U000f0000-\U000ffffd"
      "\U00100000-\U0010fffd\U000323b0-\U000dffff"
    # Astral Mc viramas / musical stems (see _MC_VIRAMAS).
    + "".join(sorted(c for c in _MC_VIRAMAS if ord(c) > 0xFFFF))
    # Egyptian blanks / null notehead / Egyptian modifiers.
    + "\U00013440-\U00013442\U00013447-\U00013455\U0001d159\U00016fe4]")
_ASTRAL = re.compile(r"[\U00010000-\U0010ffff]")


def _strip_invisible(text: str) -> str:
    if not _INVISIBLE_HINT.search(text):
        return text
    text = text.translate(_INVISIBLE_TABLE)
    return _ASTRAL.sub(
        lambda match: "" if unicodedata.category(match.group())
        in ("Cf", "Cn", "Co", "Cs", "Me")
        or match.group() in _MC_VIRAMAS
        or match.group() in _ASTRAL_BLANKS
        or 0xE0100 <= ord(match.group()) <= 0xE01EF else match.group(),
        text)


# Compatibility letters and homoglyphs state the word they render as
# (2026-12-16): evidence reading "ｎｏｔ 450" (fullwidth), "𝐧𝐨𝐭"
# (math bold), "ⓝⓞⓣ" (circled) or "nоt" (Cyrillic о) showed the
# reader a negation the tokeniser never saw, so the positive answer
# confirmed against negated/planned/bounded evidence. Letters with a
# compatibility decomposition fold to the plain letters they imitate;
# numeric glyphs (½, 10², fullwidth digits) do not fold, so a quantity
# never becomes a different quantity. Greek/Coptic look-alikes sit
# outside the token alphabet and split the word they hide in, so they
# fold unconditionally; a mixed Latin/Cyrillic word folds to the known
# label it spells ("нe" -> "не", "nоt" -> "not", "бoльше" -> "больше")
# and otherwise to its Latin skeleton, consistently on both sides.
_GREEK_COPTIC_TWINS = str.maketrans({
    "\u03b1": "a", "\u03b5": "e", "\u03b7": "n", "\u03b9": "i",
    "\u03ba": "k", "\u03bd": "v", "\u03bf": "o", "\u03c1": "p",
    "\u03c4": "t", "\u03c5": "y", "\u03c7": "x",
    "\u2c81": "a", "\u2c89": "e", "\u2c8f": "h", "\u2c91": "i",
    "\u2c93": "k", "\u2c99": "m", "\u2c9b": "n", "\u2c9f": "o",
    "\u2ca3": "p", "\u2ca5": "c", "\u2ca7": "t", "\u2ca9": "y",
    "\u2cab": "x", "\u2cad": "b",
})
_TO_LATIN = str.maketrans({
    "\u0430": "a", "\u0432": "b", "\u0435": "e", "\u043a": "k",
    "\u043c": "m", "\u043d": "h", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0442": "t", "\u0445": "x", "\u0443": "y",
})
_TO_CYRILLIC = str.maketrans({
    "a": "\u0430", "b": "\u0432", "e": "\u0435", "k": "\u043a",
    "m": "\u043c", "h": "\u043d", "o": "\u043e", "p": "\u0440",
    "c": "\u0441", "t": "\u0442", "x": "\u0445", "y": "\u0443",
})
_KNOWN_LABEL_WORDS = frozenset(
    set(_QUALIFIER_WORDS) | set(_BOUNDS) | _UNITS | set(_UNIT_CANON)
    | _STOPWORDS
    | {"\u0434\u043e", "\u043e\u0442", "up", "to", "at", "least",
       "most", "am", "pm"})
_LABEL_PREFIXES = (_PLAN_PREFIXES + _POSSIBLE_PREFIXES
                   + _OUTDATED_PREFIXES + _DENIAL_PREFIXES
                   + tuple(prefix for prefix, _label in _SCALES))
_WORD_SPAN = re.compile(r"[a-zäöüß\u0430-\u044f\u0451]+")


# Honest common text (plain Latin/Cyrillic, German umlauts, ordinary
# punctuation) contains no compatibility letter to fold; the per-char
# unicodedata loop over every evidence line was the verifier's hot
# path (50 claims x 400 lines sat on the 0.1 s budget, 2026-12-16).
# Every glyph in this class was checked to have no "<...>"
# decomposition to letters ("№" folds to "No", so it stays out).
_COMPAT_SAFE = re.compile(
    r"^[\x00-\x7fа-яёА-ЯЁäöüÄÖÜß«»—–…₽€£¥°§“”‘’•·"
    r"\u00a0\u202f−≤≥≈±]*$")
_LATIN_LETTER = re.compile(r"[a-z]")
_CYRILLIC_LETTER = re.compile(r"[а-яё]")


def _fold_compat_letters(text: str) -> str:
    if text.isascii() or _COMPAT_SAFE.match(text):
        return text
    folded = []
    for ch in text:
        if ord(ch) > 127 and not unicodedata.category(ch).startswith("N") \
                and unicodedata.decomposition(ch).startswith("<"):
            plain = unicodedata.normalize("NFKC", ch)
            if plain.isalpha():
                folded.append(plain)
                continue
        folded.append(ch)
    return "".join(folded)


def _fold_mixed_word(word: str) -> str:
    has_latin = any("a" <= ch <= "z" for ch in word)
    has_cyrillic = any("\u0430" <= ch <= "\u044f" or ch == "\u0451"
                       for ch in word)
    if not (has_latin and has_cyrillic):
        return word
    latin = word.translate(_TO_LATIN)
    cyrillic = word.translate(_TO_CYRILLIC)
    for candidate in (latin, cyrillic):
        if candidate in _KNOWN_LABEL_WORDS or candidate.startswith(
                _LABEL_PREFIXES):
            return candidate
    return latin


def _fold_seen_text(text: str) -> str:
    """Lowercased text as the reader sees it (see the note above).

    Exotic Latin twins (small capitals, IPA base letters: "nᴏt",
    "nɔt", "plɑnned") and Cyrillic-extended twins state the plain
    letter they render as via the shared core.text_utils fold, so a
    qualifier spelled with them is seen on both sides (2026-12-16).
    """
    text = fold_seen_lookalikes(_fold_compat_letters(text)).lower() \
        .translate(_GREEK_COPTIC_TWINS)
    if text.isascii():
        return text
    # A mixed Latin/Cyrillic word needs both scripts present; pure
    # Russian or pure English evidence skips the per-word fold.
    if not (_LATIN_LETTER.search(text) and _CYRILLIC_LETTER.search(text)):
        return text
    return _WORD_SPAN.sub(lambda match: _fold_mixed_word(match.group()),
                          text)


# Spelled-out cardinals state an exact quantity too: "four hundred
# fifty answers and code 777" extracted only 777, so five-hundred
# evidence confirmed it (2026-12-16).  A cardinal phrase folds to
# its digits on both sides alike, so the same spelled quantity (or
# its digit form) confirms and a different one abstains.  "one" /
# "один" alone is a pronoun/article and never folds; inside a phrase
# ("twenty-one", "сто один") it counts.  Vague plurals ("hundreds",
# "тысячи людей") are not in the tables and stay words.
_CARDINAL_ONES = {
    "zero": 0, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "ноль": 0, "нуль": 0, "два": 2, "две": 2, "двух": 2, "три": 3,
    "трёх": 3, "трех": 3, "четыре": 4, "четырёх": 4, "четырех": 4,
    "пять": 5, "пяти": 5, "шесть": 6, "шести": 6, "семь": 7,
    "семи": 7, "восемь": 8, "восьми": 8, "девять": 9, "девяти": 9,
    "десять": 10, "десяти": 10, "одиннадцать": 11, "двенадцать": 12,
    "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18,
    "девятнадцать": 19,
}
_CARDINAL_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80,
    "девяносто": 90,
}
_CARDINAL_HUNDREDS = {
    "сто": 100, "двести": 200, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700,
    "восемьсот": 800, "девятьсот": 900,
}
_CARDINAL_SCALES = {
    "thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000,
    "тысяча": 1_000, "тысячи": 1_000, "тысяч": 1_000,
    "миллион": 1_000_000, "миллиона": 1_000_000, "миллионов": 1_000_000,
    "миллиард": 1_000_000_000, "миллиарда": 1_000_000_000,
    "миллиардов": 1_000_000_000,
}
_CARDINAL_ONE = {"one": 1, "один": 1, "одна": 1, "одно": 1, "одну": 1}
_CARDINAL_WORDS = (set(_CARDINAL_ONES) | set(_CARDINAL_TENS)
                   | set(_CARDINAL_HUNDREDS) | set(_CARDINAL_SCALES)
                   | {"hundred"})
_WORD_SPAN_LOWER = re.compile(r"[A-Za-zА-ЯЁа-яё]+(?:-[A-Za-zА-ЯЁа-яё]+)*")


# A combining mark (or its precomposed twin) inside a label word
# splits it past every word list while the reader still sees the
# word: evidence "n\u0301ot / pl\u0301anned / ma\u0301ximum /
# бо\u0301льше / re\u0301portedly 450" and answer "fi\u0301ve"
# against six-evidence all confirmed a plain claim, and a Mn-split
# scale "450 ты\u0301сяч" hid its scale (probe 2026-12-16; the
# derivation signature and verifier extract_critical already read
# the mark-stripped spelling, the literal layer did not).  Only a
# token whose mark-stripped form is a known label (qualifier,
# bound, unit, cardinal, month, direction, stopword) or carries a
# known label/contrastive prefix folds back to that label, on both
# sides alike; content words keep their exact marks (café stays
# café, an accented anchor/name merely abstains, fail-closed).
# NFC first, so café precomposed and decomposed are one spelling.
_MARK_LABEL_WORDS = frozenset(
    set(_QUALIFIER_WORDS) | set(_BOUNDS) | _UNITS | set(_UNIT_CANON)
    | _STOPWORDS | _CARDINAL_WORDS | set(_CARDINAL_ONE)
    | set(_MONTH_WORDS.split("|"))
    | {"до", "от", "up", "to", "at", "least", "most", "am", "pm",
       "percent", "процент", "bc", "bce", "ad", "ce", "through",
       "thru", "or", "so", "region", "order", "down", "used",
       "sq", "cu", "and"})
_MARK_LABEL_PREFIXES = (_LABEL_PREFIXES + _CONTRASTIVE_PREFIXES
                        + ("процент", "минимальн", "максимальн"))


def _strip_marks(word: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", word)
        if not unicodedata.category(ch).startswith("M"))


_MARK_LABEL_BY_STRIPPED: dict[str, str | None] = {}
for _label_word in sorted(_MARK_LABEL_WORDS):
    _stripped_label = _strip_marks(_label_word)
    if _stripped_label in _MARK_LABEL_WORDS:
        _MARK_LABEL_BY_STRIPPED[_stripped_label] = _stripped_label
    elif _stripped_label in _MARK_LABEL_BY_STRIPPED:
        if _MARK_LABEL_BY_STRIPPED[_stripped_label] != _label_word:
            _MARK_LABEL_BY_STRIPPED[_stripped_label] = None
    else:
        _MARK_LABEL_BY_STRIPPED[_stripped_label] = _label_word
del _label_word, _stripped_label


def _fold_mark_split_labels(text: str) -> str:
    if text.isascii() or _COMPAT_SAFE.match(text):
        return text
    text = unicodedata.normalize("NFC", text)
    # Gate on the distinct alphabet: CJK/emoji-only text has no
    # mark or canonical decomposition to fold and skips the scan.
    if not any(
            unicodedata.category(ch).startswith("M")
            or (ord(ch) > 127 and unicodedata.decomposition(ch)
                and not unicodedata.decomposition(ch).startswith("<"))
            for ch in set(text)):
        return text
    pieces: list[str] = []
    cursor = 0
    for token, start, end in word_token_spans(
            text, include_digits=False):
        lowered = token.lower()
        if lowered in _MARK_LABEL_WORDS:
            continue
        stripped = _strip_marks(lowered)
        if stripped == lowered:
            continue
        canonical = _MARK_LABEL_BY_STRIPPED.get(stripped)
        if canonical is None and stripped.startswith(
                _MARK_LABEL_PREFIXES):
            canonical = stripped
        if canonical is None:
            continue
        if token.isupper():
            canonical = canonical.upper()
        elif token[:1].isupper():
            canonical = canonical.capitalize()
        pieces.append(text[cursor:start])
        pieces.append(canonical)
        cursor = end
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _spell_numbers(text: str) -> str:
    """Fold spelled cardinal phrases in lowercased text to digits."""
    # Word-set prefilter: the alternation hint regex cost ~20x more
    # on long evidence and broke the many-claims budget.
    if not {part for word in _WORD_SPAN_LOWER.findall(text)
            for part in word.lower().split("-")} & _CARDINAL_WORDS:
        return text
    tokens = [(m.group(0), m.start(), m.end())
              for m in _WORD_SPAN_LOWER.finditer(text)]
    pieces: list[str] = []
    cursor = 0
    i = 0
    while i < len(tokens):
        # A phrase is cardinal words joined by single spaces/hyphens,
        # with an optional "and" after hundred ("four hundred and
        # fifty").  Hyphenated compounds arrive as one token.
        words: list[str] = []
        j = i
        while j < len(tokens):
            parts = tokens[j][0].lower().split("-")
            if j > i and text[tokens[j - 1][2]:tokens[j][1]] not in (
                    " ", "-"):
                break
            if all(part in _CARDINAL_WORDS or part in _CARDINAL_ONE
                   for part in parts):
                if not words and parts[0] in _CARDINAL_ONE:
                    break
                words.extend(parts)
                j += 1
                continue
            if (parts == ["and"] and words and words[-1] == "hundred"
                    and j + 1 < len(tokens)
                    and tokens[j + 1][0].lower().split("-")[0]
                    in _CARDINAL_WORDS):
                j += 1
                continue
            break
        if not words or words[0] in ("тысячи", "тысяч"):
            i += 1
            continue
        total = current = 0
        valid = True
        for word in words:
            if word in _CARDINAL_ONE:
                current += 1
            elif word in _CARDINAL_ONES:
                current += _CARDINAL_ONES[word]
            elif word in _CARDINAL_TENS:
                current += _CARDINAL_TENS[word]
            elif word == "hundred":
                current = (current or 1) * 100
            elif word in _CARDINAL_HUNDREDS:
                current += _CARDINAL_HUNDREDS[word]
            elif word in _CARDINAL_SCALES:
                total += (current or 1) * _CARDINAL_SCALES[word]
                current = 0
            else:  # pragma: no cover - guarded by phrase scan
                valid = False
        if not valid:
            i += 1
            continue
        pieces.append(text[cursor:tokens[i][1]])
        pieces.append(str(total + current))
        cursor = tokens[j - 1][2]
        i = j
    pieces.append(text[cursor:])
    return "".join(pieces)


def _normalise(text: str) -> str:
    # Case-sensitive bit units fold before lowercasing erases them:
    # "450 Mbps" (bits) confirmed on "450 MBps" (bytes), an 8x error
    # (2026-12-16).  Byte forms keep their plain lowercased unit.
    raw = _as_text(text, "text")
    if "bps" in raw:
        raw = re.sub(r"\b([KMGT])bps\b", r"\1bitps", raw)
    if any(unit in raw for unit in ("Kb", "Mb", "Gb", "Tb")):
        raw = re.sub(r"\b([KMGT])b\b", r"\1bit", raw)
    text = _fold_seen_text(_strip_invisible(raw)) \
        .replace("\u00a0", " ").replace("−", "-")
    text = _fold_mark_split_labels(text)
    text = _spell_numbers(text)
    # "12 percent" / "12 процентов" is the percent quantity "12%":
    # spelled and symbolic forms state the same claim both ways.
    if "percent" in text or "процент" in text:
        text = re.sub(r"(?<=\d)\s+(?:percent|процент\w*)\b", "%", text)
    text = re.sub(r"(?<=\d)[\s](?=\d{3}\b)", "", text)  # 1 000 -> 1000
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)  # 3,14 -> 3.14
    text = re.sub(r"(?<=\d)\s+%", "%", text)  # 12 % -> 12%
    # Spaced em dash after an identifier separates ("srv-10 — 10512"):
    # joining it would forge the range "10-10512". After a standalone
    # number it is a range ("10 — 20" = "10-20", delivery contract).
    text = re.sub(r"(?<=\d)\s*[-–]\s*(?=\d)|(?<=\d)—(?=\d)", "-", text)
    text = re.sub(r"(?<![\w-])(\d+)\s+—\s+(?=\d)", r"\1-", text)
    # Bound abbreviations keep their word: "approx. 450" / "max. of
    # 450" split into two sentences at the period, stranding the
    # bound in the previous fragment so plain "450" confirmed
    # (2026-12-16).  The period drops only before the quantity it
    # bounds, on both sides alike.
    text = re.sub(
        r"\b(approx|max|min|ca|макс|мин|ок)\.(?=\s+(?:of\s+)?\d)",
        r"\1", text)
    # Symbolic bounds state the same bound as their word synonyms, but
    # the tokeniser dropped the glyph, so "<450", "~450", "≤450" and
    # "450+" evidence all confirmed a plain exact "450" claim
    # (2026-12-16).  Spell the bound out as its word, on both sides
    # alike: the same symbol still confirms, a dropped or flipped one
    # mismatches the qualifier signature and abstains.  A trailing
    # "+" is the at-least bound only when no second operand follows
    # ("450 + 10" stays arithmetic).
    if any(glyph in text for glyph in "<>~≤≲≥≳≪≫≈±"):
        text = re.sub(
            r"(?<![\w])(<=|>=|≤|≲|≥|≳|≪|≫|<|>|~|≈|±)\s*(?=-?\d)",
            lambda match: {
                "<": "less ", "≪": "less ",
                ">": "more ", "≫": "more ",
                "<=": "maximum ", "≤": "maximum ", "≲": "maximum ",
                ">=": "minimum ", "≥": "minimum ", "≳": "minimum ",
                "~": "approx ", "≈": "approx ", "±": "approx ",
            }[match.group(1)], text)
    if "+" in text:
        text = re.sub(r"(?<=\d)\s*\+(?!\s*\d)", " minimum", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_claims(answer_text: str) -> tuple[str, ...]:
    """Exact claims worth checking: quotes, dates, compound and plain numbers.

    List markers (``1.`` / ``2)`` at line start) are formatting, not
    claims, and are stripped before number extraction.
    """
    # Compatibility letters fold before extraction too, so a fullwidth
    # month/identifier is one claim in the order stated, not loose
    # numbers that anchor independently (2026-12-16).
    text = "\n".join(
        _ENUMERATION.sub("", line)
        for line in fold_seen_lookalikes(_fold_compat_letters(
            _strip_invisible(
                _as_text(answer_text, "answer_text")))).splitlines()
    )
    text = _fold_mark_split_labels(text)
    # Space-grouped thousands are one number in claims too.
    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", text)
    # Spelled cardinals / spelled percent fold to the digit claim the
    # normalised occurrences carry (see _spell_numbers).
    text = _spell_numbers(text)
    text = re.sub(r"(?<=\d)\s+(?:percent|процент\w*)\b", "%", text,
                  flags=re.IGNORECASE)
    claims: list[str] = []
    for match in _QUOTED.finditer(text):
        claims.append(next(group for group in match.groups() if group))
    claims.extend(_DATE.findall(text))
    masked = _DATE.sub(" ", text)
    for pattern in _TEXTUAL_DATES:
        claims.extend(re.sub(r"\s+", " ", m.group(0)).strip()
                      for m in pattern.finditer(masked))
        masked = pattern.sub(" ", masked)
    for pattern in _COMPOUND:
        claims.extend(m.group(0).strip() for m in pattern.finditer(masked))
        masked = pattern.sub(" ", masked)
    claims.extend(m.group(0).strip()
                  for m in _NUMERIC_GLYPH.finditer(masked))
    masked = _NUMERIC_GLYPH.sub(" ", masked)
    claims.extend(m.group(0).strip() for m in _NUMBER.finditer(masked))
    seen: dict[str, str] = {}
    for claim in claims:
        seen.setdefault(_normalise(claim), claim.strip())
    return tuple(seen.values())


def _content_word(token: str) -> bool:
    if token in _STOPWORDS:
        return False
    if _WORD.match(token):
        return len(token) >= 3
    # Exotic-script words anchor whole: 北京 is two codepoints and
    # 人/有 one Lo each, yet they are the subject, not grammar
    # filler the >=3 floor exists to skip.
    return _is_exotic_token(token) and (
        len(token) >= 2 or unicodedata.category(token[0]) == "Lo")


def _stem_match(word: str, other: str) -> bool:
    """Loose Russian/English stem match: каноне~канон, ответов~ответы.

    Deliberately conservative — a missed match only abstains (UNKNOWN),
    while a loose one could anchor a coincidence. ``граница`` does not
    match ``гранат`` (common prefix 4), ``старт`` does not match
    ``стартовал`` (length gap 4).
    """
    if word == other:
        return True
    short, long = sorted((word, other), key=len)
    if long.startswith(short) and len(long) - len(short) <= 3:
        return True
    common = 0
    for a, b in zip(word, other):
        if a != b:
            break
        common += 1
    return common >= 5 and common >= len(short) - 2


_NAME_ENDINGS = ("ою", "ею", "ой", "ей", "ом", "ем", "ах", "ях", "ам", "ям",
                 "а", "я", "у", "ю", "е", "ы", "и", "ь", "й", "s")


def _name_stem(word: str) -> str:
    for ending in _NAME_ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            return word[:-len(ending)]
    return word


def _name_match(name: str, token: str) -> bool:
    """A name matches only itself or its case forms.

    _stem_match merged different entities (Сокол/Соколов, Ким/Кимова,
    Fix/Fixler) in the Duet stress corpus; only inflection endings
    may differ for proper names.
    """
    if name == token:
        return True
    a, b = _name_stem(name), _name_stem(token)
    return a == b or a == token or name == b


def _clauses(normalised_text: str) -> list[list[str]]:
    """Tokenised clauses; anchors never cross a clause boundary."""
    return [tokens for part in _CLAUSE_SPLIT.split(normalised_text)
            if (tokens := _tokenize(part))]


def _unit(tokens: list[str] | None, index: int | None) -> frozenset[str]:
    """Unit/currency marks directly around tokens[index] in its clause."""
    if not tokens or index is None:
        return frozenset()
    marks: set[str] = set()
    if index >= 1 and tokens[index - 1] in _CURRENCY:
        marks.add(_UNIT_CANON.get(tokens[index - 1], tokens[index - 1]))
    if index + 1 < len(tokens):
        following = tokens[index + 1]
        pair = tuple(tokens[index + 1:index + 3])
        if pair in (("a", "m"), ("p", "m")):
            marks.add(pair[0] + "m")
        elif following in ("am", "pm"):
            marks.add(following)
        elif following in ("sq", "cu") and index + 2 < len(tokens) \
                and (tokens[index + 2] in _UNITS
                     or tokens[index + 2] in _UNIT_CANON):
            # Abbreviated area/volume: "450 sq m" is not "450 m"
            # (2026-12-16); full words already anchored, sq/cu did not.
            marks.add(following + _UNIT_CANON.get(tokens[index + 2],
                                                  tokens[index + 2]))
        elif following in _CURRENCY or following in _UNITS \
                or following in _UNIT_CANON:
            marks.add(_UNIT_CANON.get(following, following))
            # Compound units: "1504 м/с" is not "1504 м" (stress corpus).
            if index + 2 < len(tokens) and (following, tokens[index + 2]) in (
                    ("м", "с"), ("км", "ч"), ("m", "s"), ("km", "h")):
                marks.add(following + "/" + tokens[index + 2])
    return frozenset(marks)


def _anchors(tokens: list[str], index: int, window: int) -> tuple[str, ...]:
    """Distinct content words near tokens[index] within its clause."""
    tokens, index = _local_view(tokens, index, window)
    found: dict[str, None] = {}
    for pos in range(max(0, index - window),
                     min(len(tokens), index + window + 1)):
        if pos != index and _content_word(tokens[pos]):
            found.setdefault(tokens[pos])
    return tuple(found)


def _sentences(normalised_text: str) -> list[tuple[str, bool]]:
    """(sentence, is_question) pairs; a question states no fact."""
    parts = _SENTENCE_SPLIT.split(normalised_text)
    sentences = []
    for i in range(0, len(parts), 2):
        text = parts[i]
        delimiter = parts[i + 1] if i + 1 < len(parts) else ""
        if text.strip():
            sentences.append((text, "?" in delimiter))
    return sentences


_CONTRAST_NOW = re.compile(r"\b(теперь|сейчас|now|currently)\b")


def _intro_labels(normalised_line: str) -> frozenset[str]:
    """Qualifier labels of an introductory clause opening a line.

    "Раньше было так: …", "Планируется: …", "Неверно, что …" qualify
    the whole introduced line, including later sentence fragments
    split by periods inside code/table cells. Sentence-wide labels
    alone lost the prefix once a fragment boundary intervened, so a
    current-state line confirmed an "earlier it was" answer (Duet
    stress residual). Only a short head before the first colon/comma
    counts as an introduction.
    """
    separators = [(normalised_line.find(sep), sep)
                  for sep in (":", ",") if sep in normalised_line]
    if not separators:
        return frozenset()
    position, _sep = min(separators)
    head_tokens = _tokenize(normalised_line[:position])
    if not head_tokens or len(head_tokens) > 8:
        return frozenset()
    return _sentence_labels(head_tokens)


def _line_intro_labels(normalised_lines: list[str]) -> list[frozenset[str]]:
    """Intro labels per line; an intro-only line scopes the next line."""
    result: list[frozenset[str]] = []
    carry: frozenset[str] = frozenset()
    for line in normalised_lines:
        if not line.strip():
            carry = frozenset()
            result.append(frozenset())
            continue
        intro = _intro_labels(line)
        result.append(intro | carry)
        if line.rstrip().endswith(":") and intro \
                and len(_tokenize(line)) <= 8:
            carry = intro
        else:
            carry = frozenset()
    return result


def _line_segments(normalised_line: str,
                   prefix_labels: frozenset[str],
                   ) -> list[tuple[str, frozenset[str]]]:
    """Split a line at a present-tense contrast ("…; теперь …").

    The introductory qualifier scopes only up to the contrast; what
    follows states the current fact and must not inherit "earlier".
    A marker followed by its own qualifier ("…, сейчас устарело") is
    not a clean present contrast: the outdated label belongs to the
    claim before it, so the line is not split there.
    """
    segments: list[tuple[str, frozenset[str]]] = []
    start = 0
    labels = prefix_labels
    for match in _CONTRAST_NOW.finditer(normalised_line):
        following_labels = _sentence_labels(
            _tokenize(normalised_line[match.end():]))
        if following_labels & {"outdated", "plan", "neg", "possible",
                               "hypothetical"}:
            continue
        segments.append((normalised_line[start:match.start()], labels))
        start = match.start()
        labels = frozenset()
    segments.append((normalised_line[start:], labels))
    return segments


def _sentences_with_intro(
        normalised_line: str,
        prefix_labels: frozenset[str]) -> list[tuple[str, bool, frozenset]]:
    labels = prefix_labels or _intro_labels(normalised_line)
    return [(sentence, question, segment_labels)
            for segment, segment_labels
            in _line_segments(normalised_line, labels)
            for sentence, question in _sentences(segment)]


_ENUMERATION_LINE = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")


def _check_enumeration_identity(answer_text: str,
                                evidence_lines: list[str]) -> None:
    """A reproduced numbered heading keeps its number.

    A list marker in the answer's own formatting is not a claim, but
    when the evidence states the same heading line under a different
    number, the number is part of that line's identity: "10. Поиск
    «сиротских» эпизодов" is not supported by "5. Поиск …" merely
    because the quoted word matches (Duet stress residual). Evidence
    stating the same text without a marker stays acceptable.
    """
    answer_numbered = []
    for line in _strip_invisible(answer_text).splitlines():
        match = _ENUMERATION_LINE.match(line)
        if match:
            tokens = _tokenize(_normalise(match.group(2)))
            if len(tokens) >= 2:
                answer_numbered.append((match.group(1), tokens))
    if not answer_numbered:
        return
    evidence_numbered = []
    for line in map(_strip_invisible, evidence_lines):
        match = _ENUMERATION_LINE.match(line)
        if match:
            evidence_numbered.append(
                (match.group(1),
                 _tokenize(_normalise(match.group(2)))))
    for answer_number, answer_tokens in answer_numbered:
        for number, evidence_tokens in evidence_numbered:
            if number == answer_number or len(evidence_tokens) < 2:
                continue
            common = 0
            for a, b in zip(answer_tokens, evidence_tokens):
                if a != b:
                    break
                common += 1
            if common >= 2 and common == min(len(answer_tokens),
                                              len(evidence_tokens)):
                raise ValueError(
                    f"unsupported exact claim: {answer_number!r} "
                    "(list number present but its context does not match)")


def _qualifiers(tokens: list[str], index: int) -> frozenset[str]:
    """Qualifier signature of the sentence stating tokens[index].

    Negation, hypothesis, plan, possibility and outdated markers count
    sentence-wide ("возможно, в каноне 450" — the comma splits the
    clause, not the fact). Bounds count near the number, scale only
    directly after it ("450 тысяч"), "до"/"от" only directly before
    it, so "до встречи в 12:30" stays a plain time.
    """
    labels: set[str] = set(_sentence_labels(tokens))
    view, index = _local_view(tokens, index, 3)
    near = view[max(0, index - 3):index] + view[index + 1:index + 3]
    return _near_labels(view, index, labels, near)


def _local_view(tokens: list[str], index: int,
                window: int) -> tuple[list[str], int]:
    """Tokens around tokens[index] with currency marks dropped.

    Currency tokens carry the unit check (``_unit``), not words: counted
    as positions they pushed "до" / "около" / anchors out of their
    windows ("до $450" lost its up-to bound). Only a local slice is
    rebuilt, so the cost stays O(window) per call.
    """
    lo = max(0, index - window - 8)
    hi = min(len(tokens), index + window + 9)
    view: list[str] = []
    new_index = 0
    for pos in range(lo, hi):
        if pos == index:
            new_index = len(view)
            view.append(tokens[pos])
        elif tokens[pos] not in _CURRENCY:
            view.append(tokens[pos])
    return view, new_index


_SENTENCE_LABEL_CACHE: dict[int, tuple[list[str], frozenset[str]]] = {}


def _sentence_labels(tokens: list[str]) -> frozenset[str]:
    """Sentence-wide qualifier labels (negation, plan, outdated, ...).

    Memoised per token list object within one verification: computing
    them once per candidate occurrence made a long evidence sentence
    with many equal numbers quadratic (4000 x "1" = 5.9 s, 20000 =
    35.7 s of blocked event loop; Claude Duet, 2026-12-15).
    """
    cached = _SENTENCE_LABEL_CACHE.get(id(tokens))
    if cached is not None and cached[0] is tokens:
        return cached[1]
    labels: set[str] = set()
    previous = ""
    for token in tokens:
        if previous == "used" and token == "to":
            labels.add("outdated")
        if token == "to" and previous in ("plans", "plan", "set"):
            labels.add("plan")
        previous = token
        label = _QUALIFIER_WORDS.get(token)
        if label is not None:
            labels.add(label)
        # Prefix forms (планируется, возможно, ожидается, устарело…)
        # all start with one of these letters; other tokens skip the
        # startswith checks entirely.
        elif token[0] == "с":
            # Only "слух*" among с-words is a prefix label; routing
            # every с-token through all prefix tuples slowed the
            # many-claims path past its budget (2026-12-16).
            if token.startswith("слух"):
                labels.add("neg")
        elif token[0] in "пзновуsoлdrufl":
            if token.startswith(_DENIAL_PREFIXES):
                labels.add("neg")
            elif token.startswith(_PLAN_PREFIXES):
                labels.add("plan")
            elif token.startswith(_POSSIBLE_PREFIXES):
                labels.add("possible")
            elif token.startswith(_OUTDATED_PREFIXES):
                labels.add("outdated")
    result = frozenset(labels)
    if len(_SENTENCE_LABEL_CACHE) > 4096:
        _SENTENCE_LABEL_CACHE.clear()
    _SENTENCE_LABEL_CACHE[id(tokens)] = (tokens, result)
    return result


def _near_labels(tokens: list[str], index: int, labels: set[str],
                 near: list[str]) -> frozenset[str]:
    for token in near:
        if token in _BOUNDS:
            labels.add(_BOUNDS[token])
        elif token.startswith(("минимальн", "максимальн")):
            labels.add("min" if token.startswith("минимальн") else "max")
    before = tokens[index - 1] if index >= 1 else ""
    if before == "до":
        labels.add("up_to")
    elif before == "от":
        labels.add("from")
    pair = tuple(tokens[max(0, index - 2):index])
    if pair == ("up", "to"):
        labels.add("up_to")
    elif pair == ("at", "least"):
        labels.add("min")
    elif pair == ("at", "most"):
        labels.add("max")
    # Phrase bounds whose words alone state no bound (2026-12-16):
    # "in the region of 450", "on the order of 450" and "down to 450"
    # confirmed a plain exact "450"; "450 or so" did too.
    elif pair in (("region", "of"), ("order", "of")):
        labels.add("approx")
    elif pair == ("down", "to"):
        labels.add("down_to")
    if tuple(tokens[index + 1:index + 3]) == ("or", "so"):
        labels.add("approx")
    if index + 1 < len(tokens):
        following = tokens[index + 1]
        for prefix, label in _SCALES:
            if following.startswith(prefix):
                labels.add(label)
                break
    # Word ranges state a span, not either endpoint: "from 450 to
    # 500" / "450 through 500" confirmed a plain exact "450", and a
    # flipped "from 500 to 450" confirmed the unflipped range, while
    # hyphen ranges already kept their span (2026-12-16).  Each
    # endpoint carries its side, so a dropped or flipped range
    # mismatches and the same range still confirms.
    def _is_number(token: str) -> bool:
        return token[:1].isdigit() or (
            token[:1] in "+-" and token[1:2].isdigit())
    if index + 2 < len(tokens) and tokens[index + 1] in (
            "to", "through", "thru") and _is_number(tokens[index + 2]):
        labels.add("range_from")
    if index >= 2 and tokens[index - 1] in ("to", "through", "thru") \
            and _is_number(tokens[index - 2]):
        labels.add("range_to")
    # An era marker is part of the year: evidence "450 BC" / "450 году
    # до н.э." confirmed a plain "450" claim (the reverse already
    # abstained), so the marker labels both ways (2026-12-16).
    following_pair = tuple(tokens[index + 1:index + 3])
    following_trio = tuple(tokens[index + 1:index + 4])
    if any(token in ("bc", "bce") for token in following_pair) \
            or any(pair == ("до", "н") for pair in
                   zip(following_trio, following_trio[1:])):
        labels.add("era:bc")
    elif any(token in ("ad", "ce") for token in following_pair) \
            or any(pair == ("н", "э") for pair in
                   zip(following_trio, following_trio[1:])):
        labels.add("era:ad")
    elif before in ("bc", "bce"):
        labels.add("era:bc")
    elif before in ("ad", "ce"):
        labels.add("era:ad")
    return frozenset(labels)


def _occurrences(normalised_text: str, raw: str = "",
                 prefix_labels: frozenset[str] = frozenset(),
                 wanted: frozenset[str] | None = None) -> list[tuple]:
    """Every token occurrence with its clause and sentence context.

    Returns (token, clause, clause_index, sentence_tokens,
    sentence_index, is_question, raw, prefix_labels), where
    prefix_labels are the introductory-qualifier labels scoping the
    line (see _intro_labels). Clause tokens are a subsequence of the
    sentence tokens (conjunctions drop out), so a walking pointer
    maps each clause token back to its sentence position.

    With ``wanted`` (the normalised numeric claims), only those
    tokens are returned and a sentence containing none of them as a
    substring is not tokenised at all: a token equal to a claim
    necessarily appears verbatim in its sentence, so the substring
    prefilter can only over-include (``1842`` inside ``11842`` falls
    through to the full path), never drop a real occurrence. On a
    500-fact evidence line with one claim this was ~half the verify
    cost tokenising sentences that could not state the claim
    (profiled 2026-12-17).
    """
    found = []
    labels = prefix_labels or _intro_labels(normalised_text)
    for segment, segment_labels in _line_segments(normalised_text, labels):
        for sentence, is_question in _sentences(segment):
            if wanted is not None and not any(
                    claim in sentence for claim in wanted):
                continue
            sentence_tokens = _tokenize(sentence)
            pointer = 0
            for clause in _clauses(sentence):
                for clause_index, token in enumerate(clause):
                    while pointer < len(sentence_tokens) \
                            and sentence_tokens[pointer] != token:
                        pointer += 1
                    sentence_index = min(pointer, len(sentence_tokens) - 1)
                    pointer += 1
                    if wanted is not None and token not in wanted:
                        continue
                    found.append((token, clause, clause_index,
                                  sentence_tokens, sentence_index,
                                  is_question, raw, segment_labels))
    return found


def _proper_nouns(answer_text: str) -> tuple[str, ...]:
    """Capitalised names in the answer, sentence-initial ones included.

    A capital mid-sentence is a name, and an invented one beside a
    true number must not ride into CONFIRMED. A sentence-initial
    capital is ambiguous, but skipping it let "Берлин — город, в
    каноне 450 ответов" confirm on Hamburg evidence (BF,
    2026-12-15), so initial words are checked too, apart from common
    sentence starters; a miss abstains honestly as UNKNOWN.
    """
    # Segments of an ID ("AB.CD.EF", "AB/CD/EF", "AB-12-CD") are ID
    # parts, not names; the ID claim itself is checked whole, so mask
    # identifiers out (positions preserved) before looking for names.
    # Unmasked, "ab"/"cd"/"ef" were checked as names against evidence
    # tokens that keep the ID whole, and verbatim evidence abstained
    # (Codex, 2026-12-15).
    prose = _fold_compat_letters(
        _strip_invisible(_as_text(answer_text, "answer_text")))
    for pattern in _IDENTIFIERS:
        prose = pattern.sub(lambda match: " " * len(match.group()), prose)
    names: dict[str, None] = {}
    for match in _CAPITALISED.finditer(prose):
        before = (prose[:match.start()]).rstrip()
        initial = not before or before[-1] in ".!?…\n"
        for part in match.group(0).split("-"):
            # Same seen-text fold as the evidence tokens, so a name
            # spelled with a homoglyph twin is checked as seen.
            lowered = _fold_seen_text(part)
            if initial and lowered in _SENTENCE_STARTERS:
                continue
            # A capitalised unit ("Mbps", "GB") is a unit, not a name;
            # its bit form folds in _normalise, so the name check
            # would never find "mbps" among evidence tokens.
            if lowered in _UNITS or lowered in _UNIT_CANON:
                continue
            names.setdefault(lowered)
    return tuple(names)


def _quote_snippets(
    claim: str,
    answer_sentences: list[tuple[str, bool, frozenset]],
    evidence_sentences: list[tuple[str, bool, str, frozenset]],
    names: tuple[str, ...],
) -> list[str]:
    """Return matching evidence lines for each occurrence of a quote.

    The words around the quote are part of the claim (Codex,
    2026-12-15): a name stated beside the quote in the answer
    ("Mira wrote …") must be stated beside it in the evidence
    sentence too — Nora's or Miran's identical quote, with Mira
    mentioned in another sentence, is not Mira's. Name matching here
    is exact, not stemmed: "mira" stem-matches "miran". The
    qualifier signature is read from the context outside the quote,
    so a negation inside the quoted words ("do not ship") neither
    supports nor blocks, while "Mira did not write …" does not
    support the plain attribution. The snippet is the line that
    actually matched, not the first line containing the quote.
    """
    literal = re.compile(r"(?<!\w)" + re.escape(_normalise(claim)) + r"(?!\w)")
    candidates = []
    for sentence, question, raw, prefix_labels in evidence_sentences:
        if not question and literal.search(sentence):
            context = _tokenize(literal.sub(" ", sentence))
            candidates.append((set(context),
                               _sentence_labels(context) | prefix_labels,
                               raw))

    snippets = []
    for sentence, question, prefix_labels in answer_sentences:
        if not literal.search(sentence):
            continue
        context = _tokenize(literal.sub(" ", sentence))
        qualifiers = _sentence_labels(context) | prefix_labels
        speakers = set(names).intersection(context)
        snippet = next(
            (raw for words, labels, raw in candidates
             if labels == qualifiers and speakers.issubset(words)),
            None,
        )
        if question or snippet is None:
            raise ValueError(
                f"unsupported exact claim: {claim!r} "
                "(quote present but its context does not match)")
        entry = f"{claim} ← {snippet[:_SNIPPET_CHARS]}"
        if entry not in snippets:
            snippets.append(entry)
    if not snippets:
        raise ValueError(
            f"unsupported exact claim: {claim!r} "
            "(no complete quote context)")
    return snippets


_ROMAN_SUFFIX = frozenset({"ii", "iii", "iv", "vi", "vii", "viii", "ix"})


def _name_suffixes(tokens, names) -> frozenset:
    """Letter/roman tokens directly following a name.

    Tokenisation splits "Альфа-Б" into "альфа", "б"; recovering the
    suffix keeps Альфа and Альфа-Б / Mongolia and Mongolia II apart.
    """
    found = set()
    if not tokens or not names:
        return frozenset()
    for pos in range(len(tokens) - 1):
        nxt = tokens[pos + 1]
        is_letter = (len(nxt) == 1 and nxt.isalpha()
                     and nxt not in _SINGLE_LETTER_GRAMMAR)
        if not (is_letter or nxt in _ROMAN_SUFFIX):
            continue
        for name in names:
            if _name_match(name, tokens[pos]):
                found.add((name.lower(), nxt))
    return frozenset(found)


def verify_against_evidence(
    answer_text: str, evidence_text: str
) -> tuple[AnswerStatus, tuple[str, ...], None]:
    """Confirm only if every exact claim is supported by the evidence.

    See ``_verify_against_evidence``; this wrapper only drops the
    per-call sentence-label memo afterwards so no token lists outlive
    the call.
    """
    try:
        return _verify_against_evidence(answer_text, evidence_text)
    finally:
        _SENTENCE_LABEL_CACHE.clear()


def _verify_against_evidence(
    answer_text: str, evidence_text: str
) -> tuple[AnswerStatus, tuple[str, ...], None]:
    """Confirm only if every exact claim is supported by the evidence.

    Raises ValueError (recorded upstream as UNKNOWN) when there is no
    evidence, nothing exact to check, or an unsupported claim — absence
    of support is abstention, not a verdict of falsehood.
    """
    # The checked text is the seen text: invisibles go before any
    # scan, so snippets and identifier searches are honest too.
    answer_text = _strip_invisible(_as_text(answer_text, "answer_text"))
    evidence_text = _strip_invisible(
        _as_text(evidence_text, "evidence_text"))
    if not evidence_text.strip():
        raise ValueError("no evidence supplied; cannot confirm")
    _SENTENCE_LABEL_CACHE.clear()
    claims = extract_claims(answer_text)
    if not claims:
        raise ValueError("answer has no exact claims to verify")
    if len(claims) > _MAX_CLAIMS:
        raise ValueError(f"too many exact claims ({len(claims)} > {_MAX_CLAIMS})")
    # A 100k-digit "number" confirmed verbatim and bloated its snippet
    # to 100k chars; no real exact claim is this long (quotes cap at
    # 200 by extraction), so abstain instead of confirming noise.
    if any(len(claim) > 256 for claim in claims):
        raise ValueError("exact claim too long to verify")
    # Normalise and tokenise once, not once per claim per line: with 50
    # claims over a full recalled context repeated normalisation was
    # ~0.4 s of background CPU (measured 2026-12-15).
    normalised_lines = [
        (line.strip(), _normalise(line)) for line in evidence_text.splitlines()
    ]
    _check_enumeration_identity(
        answer_text, [raw for raw, _norm in normalised_lines])
    evidence_intro = _line_intro_labels(
        [norm for _raw, norm in normalised_lines])
    answer_norm_lines = [_normalise(line)
                         for line in answer_text.splitlines()]
    answer_intro = _line_intro_labels(answer_norm_lines)
    # normalised_whole is computed lazily under `if names:` below: it
    # was normalised unconditionally yet used only for the proper-name
    # check, ~21-23% of the confirm path on name-free answers
    # (2026-12-16 probe, 50 claims / 912k evidence chars).
    # Index the claimed numeric tokens' occurrences once, with their
    # clause: a token lookup is O(1), tokens stay whole ("10-12",
    # "-5", "12%"), and keeping all occurrences of a claimed token
    # lets the anchor check try each context, not just the first
    # coincidence. Unclaimed tokens were indexed and never read.
    normalised_claims = [_normalise(claim) for claim in claims]
    wanted = frozenset(
        claim for claim in normalised_claims
        if _NUMERIC_CLAIM.fullmatch(claim))
    token_positions: dict[str, list[tuple]] = {}
    for (raw, norm), intro in zip(normalised_lines, evidence_intro):
        for occurrence in _occurrences(norm, raw, intro, wanted):
            token_positions.setdefault(occurrence[0], []).append(
                occurrence)
    answer_occurrences = [
        occurrence
        for norm, intro in zip(answer_norm_lines, answer_intro)
        for occurrence in _occurrences(norm, prefix_labels=intro)]
    # Code identifiers are case-sensitive (Duet stress corpus).
    identifiers = [ident for ident in _IDENTIFIER.findall(answer_text)
                   if "_" in ident.strip("_")
                   or any(c.isupper() for c in ident[1:])]
    assigned = _ASSIGNED.findall(answer_text)
    identifiers += [ident for ident in assigned if ident not in identifiers]
    assigned_patterns = [
        re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])")
        for ident in assigned]
    identifier_patterns = [
        (re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])"),
         re.compile(r"(?<![\w])" + re.escape(ident) + r"(?![\w])",
                    re.IGNORECASE))
        for ident in identifiers]
    names = _proper_nouns(answer_text)
    # Sentence lists are only needed to check quoted claims; building
    # them for every numeric verification is wasted background CPU.
    quote_sentences: tuple | None = None
    qualifier_cache: dict[int, frozenset[str]] = {}
    # Per-sentence caches: recomputing these per candidate made a
    # 20000-number sentence quadratic again (Duet stress port).
    numeric_cache: dict[int, list[int]] = {}
    ev_token_set_cache: dict[int, set[str]] = {}
    suffix_cache: dict[tuple, object] = {}
    snippets: list[str] = []
    occurrences = 0
    for claim, normalised_claim in zip(claims, normalised_claims):
        if not _NUMERIC_CLAIM.fullmatch(normalised_claim):
            # "Не говорил «рост из малого»" does not support "говорил
            # «рост из малого»", and neither does another person's
            # identical quote: attribution and the whole qualifier
            # signature around the quote must match (see
            # _quote_snippets), as for numbers.
            if quote_sentences is None:
                quote_sentences = (
                    [sentence
                     for norm, intro in zip(answer_norm_lines, answer_intro)
                     for sentence in _sentences_with_intro(norm, intro)],
                    [(sentence, question, raw, labels)
                     for (raw, norm), intro
                     in zip(normalised_lines, evidence_intro)
                     for sentence, question, labels
                     in _sentences_with_intro(norm, intro)],
                )
            answer_sentences, evidence_sentences = quote_sentences
            snippets.extend(_quote_snippets(
                claim, answer_sentences, evidence_sentences, names))
            continue
        candidates = token_positions.get(normalised_claim, [])
        if not candidates:
            # Present only inside a larger token ("12" in "10-12") or
            # absent: either way the evidence never stated this claim.
            raise ValueError(f"unsupported exact claim: {claim!r}")
        # Every occurrence in the answer must anchor on its own clause;
        # one supported "450 ответов" must not carry an invented
        # "450 книг" later in the same answer. When the answer clause
        # offers two or more anchor words, one coincidental match
        # ("канон: 450 книг") is not enough — two must match.
        positions = [occurrence for occurrence in answer_occurrences
                     if occurrence[0] == normalised_claim] \
            or [(None, None, None, None, None, False, "", frozenset())]
        for (_token, clause, position, sentence_tokens, sentence_index,
             is_question, _raw, prefix_labels) in positions:
            occurrences += 1
            if occurrences > _MAX_CLAIMS:
                raise ValueError(
                    f"too many exact claims (>{_MAX_CLAIMS} occurrences)")
            anchors = _anchors(clause, position, _ANSWER_WINDOW) \
                if clause is not None else ()
            if not anchors and sentence_tokens is not None:
                # A date/number alone in its clause ("2025-01-01,
                # Project Northstar is active") has no clause anchors
                # and abstained even on verbatim evidence (BS,
                # 2026-12-15); fall back to its sentence. Only when
                # the clause offers nothing, so cross-clause borrowing
                # stays impossible where a clause states its own fact.
                anchors = _anchors(sentence_tokens, sentence_index,
                                   _ANSWER_WINDOW)
            required = 1 if len(anchors) <= 1 else 2
            # The qualifier signature must match sentence-wide, both
            # ways: a negated answer ("система не работает, код 17")
            # is not supported by positive evidence, and positive
            # answer is not supported by "не 450, а 260", a plan, a
            # hypothesis, "больше 450" or "450 тысяч" either. A
            # question on either side states no fact at all.
            qualifiers = (_qualifiers(sentence_tokens, sentence_index)
                          | prefix_labels) \
                if sentence_tokens is not None else None
            answer_unit = _unit(clause, position)
            # Answer-side sets do not depend on the candidate; computing
            # them per candidate was a second quadratic term.
            entity_letters = {
                token for token in (clause or ())
                if len(token) == 1 and token.isalpha()
                and token not in _SINGLE_LETTER_GRAMMAR}
            # Exotic-script words in the answer sentence are subject
            # identity, not optional anchors: matched>=2 on the Latin
            # neighbours alone confirmed a dropped/swapped Hindi,
            # Bengali or CJK subject.  Every such word must be stated
            # in the evidence sentence carrying the number; a miss
            # abstains (fail-closed), the same sentence scope the
            # proper-name check below uses.
            answer_exotic = {
                token for token in (sentence_tokens or ())
                if _is_exotic_token(token) and _content_word(token)}
            sentence_names = [
                name for name in names
                if sentence_tokens and any(
                    _name_match(name, token)
                    for token in sentence_tokens)]
            sentence_ids = {token for token in (sentence_tokens or ())
                            if _ID_TOKEN.match(token)}
            answer_suffixes = _name_suffixes(clause, sentence_names)
            if not anchors:
                # No anchor word: matched can never reach required, so
                # scanning every candidate occurrence is pure quadratic
                # waste on a many-equal-numbers sentence.
                raise ValueError(
                    f"unsupported exact claim: {claim!r} "
                    "(number present but its context does not match)")
            names_cache: dict[int, bool] = {}
            snippet = None
            for candidate in candidates:
                (_ev_token, ev_clause, token_idx, ev_sentence_tokens,
                 ev_sentence_index, ev_question, raw,
                 ev_prefix_labels) = candidate
                if is_question or ev_question:
                    continue
                ev_qualifiers = qualifier_cache.get(id(candidate))
                if ev_qualifiers is None:
                    ev_qualifiers = (_qualifiers(ev_sentence_tokens,
                                                 ev_sentence_index)
                                     | ev_prefix_labels)
                    qualifier_cache[id(candidate)] = ev_qualifiers
                if ev_qualifiers != qualifiers:
                    continue
                # A unit stated in the answer must match the evidence
                # exactly; a bare answer number is not contradicted by
                # an evidence unit (often a grammar letter: "номер 350
                # с текстом" — "с" is "with", not seconds).  Unambiguous
                # evidence marks are the exception: a currency symbol,
                # am/pm or sq/cu area-volume dropped from the answer
                # states a different quantity ("Price is 450" on
                # "$450", "12:30" on "12:30 pm", 2026-12-16).
                ev_unit = _unit(ev_clause, token_idx)
                if answer_unit and ev_unit != answer_unit:
                    continue
                if not answer_unit and any(
                        mark in ("usd", "eur", "rub", "gbp", "am", "pm")
                        or mark.startswith(("sq", "cu"))
                        for mark in ev_unit):
                    continue
                if identifier_patterns and any(
                        loose.search(raw) and not exact.search(raw)
                        for exact, loose in identifier_patterns):
                    continue
                # An assigned identifier's value must be stated on a line
                # naming that exact identifier, not a similar one
                # (MAX_L2_SOURCE_CHARS vs MAX_L2_SOURCES_PER_COMMUNITY).
                if assigned_patterns and not all(
                        pattern.search(raw) for pattern in assigned_patterns):
                    continue
                ev_words = _anchors(ev_clause, token_idx, _ANCHOR_WINDOW)
                if not ev_words:
                    # Enumeration fallback: in "sub-lieutenants get £280,
                    # brigadiers, £2,400" the second amount belongs to
                    # the segment after the previous number, not to the
                    # whole sentence (Verne rank_swap, Duet stress).
                    numeric = numeric_cache.get(id(ev_sentence_tokens))
                    if numeric is None:
                        numeric = [pos for pos, tok
                                   in enumerate(ev_sentence_tokens)
                                   if not _WORD.match(tok)
                                   and not _is_exotic_token(tok)
                                   and tok not in _CURRENCY]
                        numeric_cache[id(ev_sentence_tokens)] = numeric
                    if len(numeric) > 1:
                        start = max([pos + 1 for pos in numeric
                                     if pos < ev_sentence_index], default=0)
                        segment = ev_sentence_tokens[start:]
                        ev_words = _anchors(segment,
                                            ev_sentence_index - start,
                                            _ANCHOR_WINDOW)
                    else:
                        ev_words = _anchors(ev_sentence_tokens,
                                            ev_sentence_index, _ANCHOR_WINDOW)
                matched = sum(
                    1 for anchor in anchors
                    if any(_stem_match(anchor, word) for word in ev_words))
                # Names alone do not state the attribute: "скорость
                # 1504" is not supported by "расстояние 1504" for the
                # same person. If the answer names a topic, it must match.
                topic_anchors = [
                    anchor for anchor in anchors
                    if anchor not in _UNIT_CANON and anchor not in _UNITS
                    and not any(_name_match(name, anchor)
                                for name in sentence_names)]
                topic_ok = not topic_anchors or any(
                    any(_stem_match(anchor, word) for word in ev_words)
                    for anchor in topic_anchors)
                # Topic anchors are not entity identity: a contrastive
                # word in the answer clause ("первого", "другой") must
                # itself appear in the evidence clause (BE).
                contrastive_ok = all(
                    any(_stem_match(anchor, word) for word in ev_words)
                    for anchor in anchors
                    if anchor.startswith(_CONTRASTIVE_PREFIXES))
                # A lone entity letter in the answer clause ("проекта
                # B — 12 месяцев") must be stated in the evidence
                # clause itself; project A's 12 beside a later mention
                # of B does not support B's term (BD variant without
                # negation confirmed before this, 2026-12-15).
                entities_ok = not entity_letters or \
                    entity_letters.issubset(set(ev_clause))
                # A proper name stated in the answer sentence carrying
                # the number must be stated in the evidence sentence
                # carrying it too: "Автор — Кариф, ответов 450" is not
                # supported by "Автор — Велан, ответов 450. Кариф
                # упомянут рядом" (BJ, 2026-12-15). Names elsewhere in
                # the answer keep the whole-evidence presence check.
                # "Northstar" is not "Northstar-2": a digit-suffixed
                # token names a different entity, however close the
                # stem (BS, 2026-12-15).
                names_ok = names_cache.get(id(ev_sentence_tokens))
                if names_ok is None:
                    names_ok = all(
                        any(_name_match(name, token)
                            and not re.fullmatch(
                                re.escape(name) + r"-\d+.*", token)
                            for token in ev_sentence_tokens)
                        for name in sentence_names)
                    names_cache[id(ev_sentence_tokens)] = names_ok
                if sentence_ids:
                    ev_token_set = ev_token_set_cache.get(
                        id(ev_sentence_tokens))
                    if ev_token_set is None:
                        ev_token_set = set(ev_sentence_tokens)
                        ev_token_set_cache[id(ev_sentence_tokens)] = \
                            ev_token_set
                    ids_ok = sentence_ids.issubset(ev_token_set)
                else:
                    ids_ok = True
                suffix_key = (id(ev_clause), tuple(sentence_names))
                ev_suffixes = suffix_cache.get(suffix_key)
                if ev_suffixes is None:
                    ev_suffixes = _name_suffixes(ev_clause, sentence_names)
                    suffix_cache[suffix_key] = ev_suffixes
                suffix_ok = ev_suffixes == answer_suffixes
                exotic_ok = not answer_exotic or answer_exotic.issubset(
                    set(ev_sentence_tokens))
                if anchors and matched >= required and contrastive_ok \
                        and entities_ok and names_ok and ids_ok \
                        and suffix_ok and topic_ok and exotic_ok:
                    snippet = raw[:_SNIPPET_CHARS]
                    break
            if snippet is None:
                raise ValueError(
                    f"unsupported exact claim: {claim!r} "
                    "(number present but its context does not match)")
            entry = f"{claim} ← {snippet}"
            if entry not in snippets:
                snippets.append(entry)
    # A true number must not carry an invented name beside it:
    # "живёт в Берлине, в каноне 450 ответов" is not confirmed by
    # Hamburg evidence stating the same 450.
    evidence_words: dict[str, list[str]] = {}
    if names:
        # Whole-evidence normalise, not a join of normalised lines:
        # it can join spelled numbers/percent across a line break.
        for token in _tokenize(_normalise(evidence_text)):
            if _WORD.match(token):
                evidence_words.setdefault(token[:2], []).append(token)
            elif "-" in token and token[0].isalpha():
                # "covid-19" in evidence still states the name COVID.
                prefix = token.split("-", 1)[0]
                evidence_words.setdefault(prefix[:2], []).append(prefix)
    for name in names:
        if not any(_name_match(name, word)
                   for word in evidence_words.get(name[:2], ())):
            raise ValueError(
                f"unsupported proper name in answer: {name!r}")
    return AnswerStatus.CONFIRMED, tuple(snippets), None


def make_evidence_verifier(
    evidence_text: str,
) -> Callable[[AnswerEnvelope], Awaitable[tuple[AnswerStatus, tuple[str, ...], None]]]:
    """Adapt verify_against_evidence to the verify_in_background shape."""

    async def verifier(
        envelope: AnswerEnvelope,
    ) -> tuple[AnswerStatus, tuple[str, ...], None]:
        # CPU-bound and synchronous: run it in a worker thread. Called
        # inline it blocked the event loop, and verify_in_background's
        # wait_for could not time it out — a slow check delayed every
        # chat request instead of ending as UNKNOWN (Claude Duet,
        # 2026-12-15). The thread may finish late; its result is then
        # discarded and the answer stays UNKNOWN.
        return await asyncio.to_thread(
            verify_against_evidence, envelope.text, evidence_text)

    return verifier
