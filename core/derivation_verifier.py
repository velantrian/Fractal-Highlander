"""Traceable derivation layer above the literal answer verifier.

Sandbox only.  A claim is confirmed here only when the returned result
carries a complete derivation whose inputs are exact evidence lines:
either the literal verifier already confirmed it and its snippets map
back to those lines, an anchored paraphrase window contains every
numeric/date/proper anchor of the claim with matching qualifiers, a
cued arithmetic/date computation recomputes the claimed value from
exact operands, or a deterministic structured solver recomputes a
JSON claim from the exact rows that define it.  Anything else abstains
as UNKNOWN.  No model output is ever treated as confirmation.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from fractions import Fraction
from itertools import combinations

from core.adaptive_answer import AnswerStatus
from core.answer_verifier import verify_against_evidence

_MAX_LINES = 20000
_MAX_LINE_CHARS = 20000
_MAX_CLAIM_CHARS = 20000
# A derivation check must stay a bounded background verification, not an
# unbounded scan: 20k lines of 20k chars was a 400M-char evidence shell.
_MAX_EVIDENCE_CHARS = 1_000_000
_MAX_PARAPHRASE_WINDOWS = 2000


@dataclass(frozen=True)
class SourceLine:
    index: int  # 1-based, in the evidence as supplied
    text: str


@dataclass(frozen=True)
class DerivationStep:
    operation: str
    description: str
    source_lines: tuple[SourceLine, ...]
    value: str | None = None


@dataclass(frozen=True)
class DerivationResult:
    status: AnswerStatus
    steps: tuple[DerivationStep, ...] = ()
    source_lines: tuple[SourceLine, ...] = ()
    computed_value: str | None = None
    abstain_reason: str | None = None
    literal_status: str = "unknown"
    method: str = "abstain"

    @property
    def confirmed(self) -> bool:
        return self.status is AnswerStatus.CONFIRMED


def _unknown(reason: str, literal_status: str = "unknown") -> DerivationResult:
    return DerivationResult(
        status=AnswerStatus.UNKNOWN, abstain_reason=reason,
        literal_status=literal_status)


def _confirmed(method, steps, computed=None, literal_status="unknown"):
    lines: list[SourceLine] = []
    seen = set()
    for step in steps:
        for line in step.source_lines:
            if line.index not in seen:
                seen.add(line.index)
                lines.append(line)
    if not steps or not lines:
        return _unknown("incomplete derivation trace", literal_status)
    return DerivationResult(
        status=AnswerStatus.CONFIRMED, steps=tuple(steps),
        source_lines=tuple(lines), computed_value=computed,
        literal_status=literal_status, method=method)


def _plain_str(value, max_chars: int) -> str | None:
    """Rebuild a str from its stored characters, bounded by raw length.

    A str subclass can lie in __len__/strip()/splitlines() and invent
    evidence lines that were never supplied; base-class reads cannot.
    """
    if not isinstance(value, str):
        return None
    if str.__len__(value) > max_chars:
        return None
    return str.__getitem__(value, slice(None))


def _lines(evidence) -> list[SourceLine] | None:
    if isinstance(evidence, str):
        plain = _plain_str(evidence, _MAX_EVIDENCE_CHARS)
        if plain is None:
            return None
        raw = plain.splitlines()
    elif isinstance(evidence, (list, tuple)):
        # Snapshot through the base class: a list subclass __iter__ can
        # yield invented lines, and an endless one would hang the check.
        base = list if isinstance(evidence, list) else tuple
        count = base.__len__(evidence)
        if count > _MAX_LINES:
            return None
        raw = []
        budget = _MAX_EVIDENCE_CHARS
        for i in range(count):
            item = _plain_str(base.__getitem__(evidence, i), budget)
            if item is None:
                return None
            budget -= len(item)
            raw.extend(item.splitlines() or [""])
            if len(raw) > _MAX_LINES:
                return None
    else:
        return None
    if len(raw) > _MAX_LINES or any(len(x) > _MAX_LINE_CHARS for x in raw):
        return None
    return [SourceLine(i + 1, text) for i, text in enumerate(raw)]


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "").replace("−", "-").casefold()
    text = text.replace("ё", "е")
    return re.sub(r"\s+", " ", text).strip()


_TOKEN = re.compile(r"[a-zа-я0-9]+(?:[.,:/-][a-zа-я0-9]+)*%?|[%$€£₽]")
_WORD = re.compile(r"[a-zа-я]+(?:-[a-zа-я]+)*")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(_norm(text))


# ---------------------------------------------------------------- numbers
_NUMBER_WORDS = {}
for _words, _val in [
    ("zero null ноль", 0), ("one ein eins eine einen einem einer eines "
     "один одна одно", 1),
    ("two zwei два две", 2), ("three drei три", 3),
    ("four vier четыре", 4), ("five fünf пять", 5),
    ("six sechs шесть", 6), ("seven sieben семь", 7),
    ("eight acht восемь", 8), ("nine neun девять", 9),
    ("ten zehn десять", 10), ("eleven elf одиннадцать", 11),
    ("twelve zwölf двенадцать", 12),
]:
    for _w in _words.split():
        _NUMBER_WORDS[_w] = Fraction(_val)
# German "ein" is also an article; only count it before a unit/noun anchor
# is handled by requiring numeric claims to be explicit elsewhere.  Drop
# the ambiguous article forms from standalone numeric extraction.
for _w in ("ein", "eine", "einen", "einem", "einer", "eines"):
    _NUMBER_WORDS.pop(_w, None)

_MONTHS = {}
for _i, _names in enumerate([
        "january januar января январь jan", "february februar февраля февраль feb",
        "march märz марта март mar", "april april апреля апрель apr",
        "may mai мая май", "june juni июня июнь jun",
        "july juli июля июль jul", "august august августа август aug",
        "september september сентября сентябрь sep sept",
        "october oktober октября октябрь oct",
        "november november ноября ноябрь nov",
        "december dezember декабря декабрь dec"], start=1):
    for _n in _names.split():
        _MONTHS[_n] = _i

_NUM_RE = re.compile(
    r"(?<![\w.,:/-])([-+]?\d+(?:[.,]\d+)?(?:/\d+)?)\s*(%|prozent|percent|процент\w*)?")


def _parse_number(token: str) -> Fraction | None:
    token = token.strip().replace(",", ".")
    try:
        if "/" in token:
            a, b = token.split("/", 1)
            return Fraction(int(a), int(b))
        return Fraction(token)
    except (ValueError, ZeroDivisionError):
        return None


def _numeric_values(text: str) -> list[tuple[Fraction, bool]]:
    """(value, is_percent) for digits and number words, in order."""
    out: list[tuple[Fraction, bool]] = []
    norm = _norm(text)
    spans = []
    for m in _NUM_RE.finditer(norm):
        val = _parse_number(m.group(1))
        if val is not None:
            spans.append((m.start(), val, bool(m.group(2))))
    for m in _WORD.finditer(norm):
        if m.group(0) in _NUMBER_WORDS:
            tail = norm[m.end():m.end() + 12]
            pct = bool(re.match(r"\s*(%|prozent|percent|процент)", tail))
            spans.append((m.start(), _NUMBER_WORDS[m.group(0)], pct))
    spans.sort()
    return [(v, p) for _s, v, p in spans]


_AMBIGUOUS_NUMBER = re.compile(
    r"(?<![\w.,:/-])[-+]?[1-9]\d*[.,]\d{3}(?!\d)")


def _has_ambiguous_number(text: str) -> bool:
    """1,000 / 1.000: thousands separator or decimal?  Never guess.

    Arithmetic on a guessed reading false-confirmed "total is 1" from
    "budget is 1,000"; an ambiguous operand makes the check abstain.
    """
    return bool(_AMBIGUOUS_NUMBER.search(_norm(text)))


def _dates(text: str) -> list[tuple[int, int, int]]:
    norm = _norm(text)
    found = []
    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", norm):
        found.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    months = "|".join(sorted(_MONTHS, key=len, reverse=True))
    for m in re.finditer(
            rf"\b(\d{{1,2}})\.?\s+({months})\s+(\d{{4}})\b", norm):
        found.append((int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1))))
    for m in re.finditer(
            rf"\b({months})\s+(\d{{1,2}}),?\s+(\d{{4}})\b", norm):
        found.append((int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2))))
    for m in re.finditer(rf"\b({months})\s+(\d{{4}})\b", norm):
        found.append((int(m.group(2)), _MONTHS[m.group(1)], 0))
    out = []
    for year, month, day in found:
        if day == 0:
            if 1 <= month <= 12:
                out.append((year, month, day))
            continue
        try:
            datetime(year, month, day)
        except ValueError:
            continue  # 31 February is not a date anchor
        out.append((year, month, day))
    return out


# ------------------------------------------------------------- paraphrase
_STOP = frozenset(
    "the a an is are was were be been of to in on for and or with as by at "
    "from it its this that will would can has have had der die das den dem "
    "des ein eine einen einem einer und oder ist sind war wird werden von "
    "zu zum zur in im am an auf für mit als auch sich es er sie wir "
    "и в на с по для что это как из у о об от до за не но а же был была "
    "были есть будет будут".split())
# Claim verbs that paraphrase source wording; they anchor nothing alone.
_GENERIC = frozenset(
    "defines define defined prohibits prohibit prohibited dated date "
    "connects connecting rises rise falls fall targets target allocate "
    "allocates funding total indicative below above over under more less "
    "heißt heisst gilt beziehen bezieht sich hat haben darf dürfen wird "
    "werden beteiligt überschreiten ueberschreiten bisherigen "
    "составляет равен равна равно составляет".split())
_QUALIFIERS = {
    "neg": "not never no nicht kein keine niemals не нет нельзя никогда".split(),
    "plan": "will planned planning wird werden geplant будет будут планируется".split(),
    "possible": "maybe perhaps possibly probably vielleicht возможно вероятно".split(),
    "bound_gt": "over above more свыше больше более über".split(),
    "bound_lt": "below under less ниже меньше менее unter".split(),
    "approx": "about around approximately circa etwa ungefähr около примерно".split(),
}
_UNIT_SYNONYMS = [
    {"eur", "euro", "euros", "€"}, {"usd", "dollar", "dollars", "$"},
    {"billion", "milliarden", "миллиард", "миллиарда", "миллиардов"},
    {"million", "millionen", "миллион", "миллиона", "миллионов"},
    {"year", "years", "jahre", "jahren", "jahr", "год", "года", "лет"},
    {"percent", "prozent", "процент", "процента", "процентов", "%"},
]


def _stem(word: str) -> str:
    return word[:6] if len(word) > 7 else word


def _word_matches(claim_word: str, window_tokens: set[str]) -> bool:
    if claim_word in window_tokens:
        return True
    for group in _UNIT_SYNONYMS:
        if claim_word in group and window_tokens & group:
            return True
    stem = _stem(claim_word)
    if len(stem) >= 5:
        return any(tok.startswith(stem) or stem.startswith(_stem(tok))
                   for tok in window_tokens if len(tok) >= 5)
    return False


def _qualifier_signature(text: str) -> frozenset[str]:
    toks = set(_tokens(text))
    return frozenset(name for name, words in _QUALIFIERS.items()
                     if toks & set(words))


def _proper_anchors(claim: str) -> list[str]:
    anchors = []
    for tok in re.findall(r"[A-Za-zА-ЯЁ][A-Za-zА-Яа-яЁё0-9-]*", claim):
        if tok[0].isupper() and _norm(tok) not in _STOP and _norm(tok) not in {"der","die","das","the","das","die"}:
            anchors.append(_norm(tok))
    return anchors


def _paraphrase(claim: str, lines: list[SourceLine]):
    if _has_ambiguous_number(claim):
        return None
    claim_nums = _numeric_values(claim)
    claim_dates = _dates(claim)
    date_parts = {Fraction(x) for d in claim_dates for x in d if x}
    plain_nums = [(v, p) for v, p in claim_nums
                  if p or v not in date_parts or len(claim_dates) == 0]
    content = [w for w in _WORD.findall(_norm(claim))
               if w not in _STOP and w not in _GENERIC
               and w not in _NUMBER_WORDS and w not in _MONTHS
               and len(w) >= 3]
    proper = _proper_anchors(claim)
    if not content and not plain_nums and not claim_dates:
        return None
    claim_qual = _qualifier_signature(claim)
    norm_lines = [_norm(line.text) for line in lines]
    anchors = set(content) | set(proper)
    # Lazy per-line tokenisation: tokenising every line of a large
    # evidence set cost ~17s at 5k long lines.  A cheap substring
    # prefilter (anchor prefix / unit synonym / any digit or number
    # word / month name) is a superset of the exact relevance test,
    # so only candidate windows are tokenised.
    needles = set()
    for anchor in anchors:
        needles.add(anchor[:5])
        for group in _UNIT_SYNONYMS:
            if anchor in group:
                needles.update(group)
    numeric_patterns = []
    for value, _pct in plain_nums:
        needles.update(word for word, word_value in _NUMBER_WORDS.items()
                       if word_value == value)
        if value.denominator == 1:
            numeric_patterns.append(re.compile(
                rf"(?<!\d){value.numerator}(?:[.,]0+)?(?!\d)"))
        else:
            numeric_patterns.append(re.compile(
                rf"(?<!\d){value.numerator}/{value.denominator}(?!\d)"))
    if claim_dates:
        months = {month for _y, month, _d in claim_dates}
        needles.update(name for name, month in _MONTHS.items()
                       if month in months)

    def line_relevant(i: int) -> bool:
        norm = norm_lines[i]
        if any(pattern.search(norm) for pattern in numeric_patterns):
            return True
        return any(needle in norm for needle in needles)

    _token_cache: dict[int, list[str]] = {}
    _num_cache: dict[int, list] = {}
    _date_cache: dict[int, list] = {}

    def token_line(i: int) -> list[str]:
        if i not in _token_cache:
            _token_cache[i] = _tokens(lines[i].text)
        return _token_cache[i]

    def num_line(i: int) -> list:
        if i not in _num_cache:
            _num_cache[i] = _numeric_values(lines[i].text)
        return _num_cache[i]

    def date_line(i: int) -> list:
        if i not in _date_cache:
            _date_cache[i] = _dates(lines[i].text)
        return _date_cache[i]

    relevant = [i for i in range(len(lines)) if line_relevant(i)]
    starts = sorted({max(0, i - 4) for i in relevant} |
                    {i for i in relevant})
    if len(starts) > _MAX_PARAPHRASE_WINDOWS:
        return None  # too broad to verify boundedly; abstain, don't hang
    for start in starts:
        window_tokens: list[str] = []
        window_nums: list = []
        window_dates: list = []
        for end in range(start, min(start + 5, len(lines))):
            window_tokens.extend(token_line(end))
            window_nums.extend(num_line(end))
            window_dates.extend(date_line(end))
            if plain_nums and any(
                    window_nums.count(item) < plain_nums.count(item)
                    for item in set(plain_nums)):
                continue
            if claim_dates and any(
                    window_dates.count(d) < claim_dates.count(d)
                    for d in set(claim_dates)):
                continue
            token_set = set(window_tokens)
            if proper and not all(
                    _word_matches(p, token_set) for p in proper):
                continue
            if not all(_word_matches(w, token_set) for w in content):
                continue
            if any(_has_ambiguous_number(lines[i].text)
                   for i in range(start, end + 1)):
                continue
            window_text = " ".join(norm_lines[start:end + 1])
            if _qualifier_signature(window_text) != claim_qual:
                continue
            if claim_qual:
                # A qualifier borrowed from a neighbouring subject must
                # not carry the claim ("Beta is not the owner" + "Alpha
                # is the owner" confirmed "Alpha is not the owner"):
                # qualifier, proper anchors and numbers must co-occur
                # on one exact line.
                local = False
                for i in range(start, end + 1):
                    toks = set(token_line(i))
                    if _qualifier_signature(lines[i].text) != claim_qual:
                        continue
                    if proper and not all(
                            _word_matches(p, toks) for p in proper):
                        continue
                    if plain_nums and any(
                            num_line(i).count(item) < plain_nums.count(item)
                            for item in set(plain_nums)):
                        continue
                    local = True
                    break
                if not local:
                    continue
            # Anchor span: choose occurrences minimising span; reject if
            # anchors are scattered or another numeric value intervenes
            # (Principle 1 Fairness / Principle 2 Privacy must not carry
            # "Principle 1 is Privacy").
            positions: list[list[int]] = []
            for anchor in list(dict.fromkeys(content + proper)):
                hits = [i for i, tok in enumerate(window_tokens)
                        if _word_matches(anchor, {tok})]
                if hits:
                    positions.append(hits)
            num_positions = []
            for item in plain_nums:
                hits = [i for i, tok in enumerate(window_tokens)
                        if _numeric_values(tok) == [item] or
                        (tok in _NUMBER_WORDS and
                         (_NUMBER_WORDS[tok], item[1]) == item)]
                if hits:
                    num_positions.append(hits)
            all_positions = positions + num_positions
            if all_positions:
                lo = min(min(h) for h in all_positions)
                hi = max(max(h) for h in all_positions)
                # Greedy closest cluster around each possible start.
                best_span = hi - lo
                best_pair = (lo, hi)
                for seed in sorted({h for hits in all_positions for h in hits}):
                    chosen = [min(hits, key=lambda h: abs(h - seed))
                              for hits in all_positions]
                    span = max(chosen) - min(chosen)
                    if span < best_span:
                        best_span = span
                        best_pair = (min(chosen), max(chosen))
                if best_span > 32:
                    continue
                lo, hi = best_pair
                intervening = _numeric_values(
                    " ".join(window_tokens[lo:hi + 1]))
                allowed = list(plain_nums) + [
                    (Fraction(x), False) for d in claim_dates
                    for x in d if x]
                extras = [item for item in intervening
                          if intervening.count(item) > allowed.count(item)]
                if extras:
                    continue
            identity = re.match(
                r"^(.+?)\s+(\d+(?:\.\d+)?)\s+(?:is|ist|=|:)\s+(.+?)\.?$",
                _norm(claim))
            if identity:
                left = [w for w in _WORD.findall(identity.group(1))
                        if w not in _STOP]
                right = [w for w in _WORD.findall(identity.group(3))
                         if w not in _STOP]
                number = identity.group(2)
                ok = False
                for i, tok in enumerate(window_tokens):
                    if tok != number:
                        continue
                    before = window_tokens[max(0, i - 4):i]
                    after = window_tokens[i + 1:i + 9]
                    if all(_word_matches(w, set(before)) for w in left) and \
                            all(_word_matches(w, set(after)) for w in right):
                        ok = True
                        break
                if not ok:
                    continue
            window = tuple(lines[start:end + 1])
            steps = [DerivationStep(
                "anchored_paraphrase",
                "Every numeric/date value, proper anchor and content "
                "anchor of the claim occurs in this exact source window "
                "with matching qualifiers and no intervening numeric "
                "value; number words and month names were normalised "
                "deterministically.",
                window,
                value=", ".join(str(v) for v, _p in plain_nums) or None)]
            return _confirmed("anchored_paraphrase", steps)
    return None


# ------------------------------------------------------------- arithmetic
_CUES = [
    ("sum", ("sum", "total", "итого", "сумма", "всего")),
    ("difference", ("difference", "разница", "разность")),
    ("product", ("product", "произведение")),
    ("quotient", ("quotient", "ratio", "отношение", "частное")),
    ("average", ("average", "mean", "среднее")),
    ("percent_change", ("percent change", "percentage change",
                        "процентное изменение", "изменение в процентах")),
    ("percent_of", ("percent of", "процентов от", "% of")),
]


def _subject_anchors(claim: str, extra_generic=()) -> list[str]:
    proper = _proper_anchors(claim)
    if proper:
        return proper
    unit_words = set().union(*_UNIT_SYNONYMS)
    return [w for w in _WORD.findall(_norm(claim))
            if w not in _STOP and w not in _GENERIC
            and w not in _NUMBER_WORDS and w not in _MONTHS
            and w not in unit_words and w not in extra_generic
            and len(w) >= 4]


def _arithmetic(claim: str, lines: list[SourceLine]):
    norm = _norm(claim)
    cue = next((name for name, words in _CUES
                if any(re.search(r"(?<![a-zа-я])" + re.escape(w) + r"(?![a-zа-я])", norm) for w in words)), None)
    claim_nums = _numeric_values(claim)
    # One exact claimed value only: an earlier invented number, a
    # negation/bound/approximation, or an ambiguous 1,000 reading must
    # not ride along on a recomputed last number.
    if cue is None or len(claim_nums) != 1:
        return None
    if _qualifier_signature(claim) or _has_ambiguous_number(claim):
        return None
    claimed, claimed_pct = claim_nums[0]
    if claimed_pct != (cue in ("percent_change", "percent_of")):
        return None
    cue_words = {w for _name, words in _CUES for w in words}
    subjects = _subject_anchors(claim, cue_words)
    if not subjects:
        return None
    claim_tokens = set(_tokens(claim))
    unit_groups = [group for group in _UNIT_SYNONYMS
                   if claim_tokens & group and "%" not in group]
    # Operands must come from lines anchored to the claim's subject
    # (not merely sharing a unit word: Beta's reserve confirmed
    # Alpha's total through the shared word "euros") and carrying the
    # claimed unit where one is stated.
    operands: list[tuple[Fraction, SourceLine]] = []
    needles = [a[:5] for a in subjects]
    for line in lines:
        line_norm = _norm(line.text)
        if not any(needle in line_norm for needle in needles):
            continue
        toks = set(_tokens(line.text))
        if not any(_word_matches(w, toks) for w in subjects):
            continue
        if any(not (toks & group) for group in unit_groups):
            continue
        if _has_ambiguous_number(line.text):
            continue
        for value, pct in _numeric_values(line.text):
            if not pct:
                operands.append((value, line))
        if len(operands) >= 60:
            operands = operands[:60]
            break
    results: list[tuple[Fraction, tuple[SourceLine, ...], str]] = []
    # A claimed total must account for every anchored operand: a pair
    # subset (10+20) must not confirm "total 30" when a third anchored
    # part (40) makes the total 70.
    total_claim = cue == "sum" and bool(re.search(
        r"(?<![a-zа-я])(total|итог|итого|сумма|всего)(?![a-zа-я])", norm))
    pair_operands = [] if total_claim and len(operands) > 2 else operands
    for (a, la), (b, lb) in combinations(pair_operands, 2):
        cand = []
        if cue == "sum":
            cand.append((a + b, f"{a} + {b}"))
        elif cue == "difference":
            cand += [(a - b, f"{a} - {b}"), (b - a, f"{b} - {a}")]
        elif cue == "product":
            cand.append((a * b, f"{a} * {b}"))
        elif cue == "quotient" and b and a:
            cand += [(a / b, f"{a} / {b}"), (b / a, f"{b} / {a}")]
        elif cue == "average":
            cand.append(((a + b) / 2, f"({a} + {b}) / 2"))
        elif cue == "percent_change" and a and b:
            cand += [((b - a) / a * 100, f"({b} - {a}) / {a} * 100"),
                     ((a - b) / b * 100, f"({a} - {b}) / {b} * 100")]
        elif cue == "percent_of" and b and a:
            cand += [(a / b * 100, f"{a} / {b} * 100"),
                     (b / a * 100, f"{b} / {a} * 100")]
        for value, expr in cand:
            if value == claimed:
                results.append((value, (la, lb), expr))
    if cue == "sum" and 2 < len(operands) <= 12:
        total = sum(v for v, _l in operands)
        if total == claimed:
            results.append((total, tuple(l for _v, l in operands),
                            " + ".join(str(v) for v, _l in operands)))
    if not results:
        return None
    # Ambiguous derivations (different operand sets) still confirm the
    # value, but the trace must name the one used; take the shortest.
    value, src, expr = min(results, key=lambda r: len(r[1]))
    steps = [DerivationStep(
        f"arithmetic_{cue}",
        f"Recomputed from exact operands in subject-anchored source "
        f"lines: {expr} = {value}.",
        tuple(dict.fromkeys(src)), value=str(value))]
    return _confirmed("arithmetic", steps, computed=str(value))


def _date_duration(claim: str, lines: list[SourceLine]):
    norm = _norm(claim)
    if not any(w in norm for w in ("days", "дней", "дня", "duration",
                                   "длительность", "between", "между")):
        return None
    if _qualifier_signature(claim) or _has_ambiguous_number(claim):
        return None
    claim_dates = [d for d in _dates(claim) if d[2]]
    date_parts = {Fraction(x) for d in claim_dates for x in d if x}
    claim_nums = [v for v, p in _numeric_values(claim)
                  if not p and v not in date_parts]
    if len(claim_nums) != 1:
        return None
    claimed = claim_nums[0]
    subjects = _subject_anchors(
        claim, ("days", "duration", "between", "дней", "дня",
                "длительность", "между"))
    dated: list[tuple[tuple[int, int, int], SourceLine]] = []
    for line in lines:
        if not any(ch.isdigit() for ch in line.text):
            continue
        for d in _dates(line.text):
            if d[2]:
                dated.append((d, line))
        if len(dated) >= 40:
            dated = dated[:40]
            break
    for (d1, l1), (d2, l2) in combinations(dated, 2):
        if claim_dates:
            if sorted([d1, d2]) != sorted(claim_dates):
                continue
        elif subjects:
            # Both dates must belong to the claim's subject; a Beta/
            # Gamma pair confirmed an Alpha duration before.
            anchored = []
            for line in (l1, l2):
                toks = set(_tokens(line.text))
                anchored.append(any(_word_matches(w, toks)
                                    for w in subjects))
            if not all(anchored):
                continue
        else:
            continue
        delta = abs((datetime(*d2) - datetime(*d1)).days)
        if Fraction(delta) == claimed:
            steps = [DerivationStep(
                "date_duration",
                f"Exact dates {d1} and {d2} differ by {delta} days.",
                (l1, l2), value=str(delta))]
            return _confirmed("date_duration", steps, computed=str(delta))
    return None


# ------------------------------------------------------- structured JSON
_TICK = re.compile(r"`([^`]*)`", re.S)
_ROW = re.compile(r"^\s*-\s*(\[.*\])\s*$")


def _strict_json(text: str):
    """JSON without duplicate keys (last-wins hid a contradictory
    first value) and without floats (112.0 == 112 type distortion)."""
    def no_duplicates(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate JSON key")
            obj[key] = value
        return obj

    def no_float(token):
        raise ValueError("float in structured claim")

    return json.loads(text, object_pairs_hook=no_duplicates,
                      parse_float=no_float)


_LABEL_LINE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])?\s*\*\*[^*0-9]{1,80}:?\*\*\s*:?\s*$")


def _claim_json_values(claim: str):
    ticks = _TICK.findall(claim)
    if not ticks:
        return None
    # The claim must be exactly its labelled JSON values: extra
    # substantive text ("Also Alpha guarantees 999 billion") rode
    # along on a correct structured derivation before.
    remainder = _TICK.sub("", claim)
    for line in remainder.splitlines():
        if line.strip() and not _LABEL_LINE.match(line):
            return None
    values = []
    for tick in ticks:
        try:
            values.append(_strict_json(tick))
        except (ValueError, TypeError, RecursionError):
            return None
    return values


def _json_rows(lines: list[SourceLine]):
    rows = []
    for line in lines:
        m = _ROW.match(line.text)
        if m:
            try:
                rows.append((_strict_json(m.group(1)), line))
            except (ValueError, RecursionError):
                continue
    return rows


def _frac_str(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else \
        f"{value.numerator}/{value.denominator}"


def _solve_numeric_pipeline(claim, lines, evidence_text):
    if "exact scalar settlement begins at" not in evidence_text:
        return None
    m = re.search(r"begins at\s+([-+]?\d+(?:/\d+)?)", evidence_text)
    if not m:
        return None
    if len(m.group(1)) > 64:
        return None
    initial = _parse_number(m.group(1))
    ops = [(row, line) for row, line in _json_rows(lines)
           if isinstance(row, list) and len(row) == 2
           and isinstance(row[0], str) and isinstance(row[1], str)
           and len(row[1]) <= 64]
    if initial is None or not initial or not ops or len(ops) > 1000:
        return None

    def bounded(value: Fraction) -> bool:
        return (value.numerator.bit_length() <= 16384
                and value.denominator.bit_length() <= 16384)

    def apply(current, name, operand):
        if name == "add":
            return current + operand
        if name == "percent":
            return current * (1 + operand)
        if name == "scale":
            return current * operand
        if name == "cap":
            return min(current, operand)
        if name == "floor":
            return max(current, operand)
        if name == "divide":
            return current / operand if operand else None
        if name == "round":
            if not operand:
                return None
            return math.floor(current / operand + Fraction(1, 2)) * operand
        return None

    current, intermediates, steps = initial, [], []
    for (name, operand_text), line in ops:
        operand = _parse_number(operand_text)
        if operand is None:
            return None
        nxt = apply(current, name, operand)
        if nxt is None or not bounded(nxt):
            return None
        steps.append(DerivationStep(
            f"pipeline_{name}",
            f"{name}({operand_text}) on {_frac_str(current)} "
            f"gives {_frac_str(nxt)}.", (line,), _frac_str(nxt)))
        current = nxt
        intermediates.append(_frac_str(current))
    delayed = initial
    last_round = None
    for (name, operand_text), _line in ops:
        operand = _parse_number(operand_text)
        if name == "round":
            last_round = operand
            continue
        delayed = apply(delayed, name, operand)
        if delayed is None or not bounded(delayed):
            return None
    if last_round is not None:
        delayed = apply(delayed, "round", last_round)
        if delayed is None or not bounded(delayed):
            return None
    comparison = {
        "actual_final": _frac_str(current),
        "actual_minus_delayed": _frac_str(current - delayed),
        "actual_relative_change_percent":
            _frac_str((current - initial) / initial * 100),
        "delayed_round_final": _frac_str(delayed),
    }
    expected = [intermediates, comparison]
    if _claim_json_values(claim) != expected:
        return None
    steps.append(DerivationStep(
        "pipeline_comparison",
        "Delayed-rounding counterfactual recomputed from the same exact "
        f"operation rows: {comparison}.",
        tuple(line for _row, line in ops), _frac_str(current)))
    return _confirmed("structured_numeric_pipeline", steps,
                      computed=_frac_str(current))


def _solve_route(claim, lines, evidence_text):
    if "Directed network with vertices" not in evidence_text:
        return None
    head = evidence_text.splitlines()[0] if evidence_text.splitlines() else ""
    vm = re.search(r"vertices\s+(\[[^]]*\])", head)
    sm = re.search(r"Source\s+(\w+),\s*target\s+(\w+)", head)
    cm = re.search(r"require checkpoints\s+(\[[^]]*\])\s+in "
                   r"(any order|the listed order), resource sum at most "
                   r"(\d+), and (?:avoid vertex\s+(\w+)|"
                   r"no additional forbidden vertex)", head)
    if not (vm and sm and cm):
        return None
    try:
        vertices = _strict_json(vm.group(1))
        checkpoints = _strict_json(cm.group(1))
    except ValueError:
        return None
    source, target = sm.group(1), sm.group(2)
    ordered = cm.group(2) == "the listed order"
    if len(cm.group(3)) > 12:
        return None
    resource_cap, avoid = int(cm.group(3)), cm.group(4)
    if (not isinstance(vertices, list) or not 2 <= len(vertices) <= 9
            or not all(isinstance(v, str) and v for v in vertices)
            or len(set(vertices)) != len(vertices)
            or source not in vertices or target not in vertices
            or source == target
            or not isinstance(checkpoints, list)
            or not all(isinstance(c, str) for c in checkpoints)
            or len(set(checkpoints)) != len(checkpoints)
            or not set(checkpoints) <= set(vertices)
            or (avoid is not None and avoid not in vertices)):
        return None
    arcs = [(row, line) for row, line in _json_rows(lines)
            if isinstance(row, list) and len(row) == 4]
    if not arcs or len(arcs) > 500:
        return None
    adjacency: dict[str, list] = {}
    for (tail, head_v, cost, resource), line in arcs:
        if (tail not in vertices or head_v not in vertices
                or type(cost) is not int or type(resource) is not int
                or not 0 <= cost <= 10**12
                or not 0 <= resource <= 10**12):
            return None
        adjacency.setdefault(tail, []).append((head_v, cost, resource, line))
    paths = []

    def walk(node, path, cost, resource, used_lines):
        if node == target and len(path) > 1:
            paths.append((cost, resource, tuple(path), tuple(used_lines)))
            return
        for nxt, c, r, line in adjacency.get(node, []):
            if nxt not in path:
                walk(nxt, path + [nxt], cost + c, resource + r,
                     used_lines + [line])

    walk(source, [source], 0, 0, [])

    def optimum(candidates):
        if not candidates:
            return {"cost": None, "paths": []}, []
        best = min(c for c, _r, _p, _l in candidates)
        chosen = sorted({">".join(p) for c, _r, p, _l in candidates
                         if c == best})
        used = [l for c, _r, _p, ls in candidates if c == best for l in ls]
        return {"cost": best, "paths": chosen}, used

    unconstrained, used_u = optimum(paths)

    def admissible(path, resource):
        if (avoid and avoid in path) or resource > resource_cap:
            return False
        if ordered:
            pos = [path.index(cp) if cp in path else -1
                   for cp in checkpoints]
            return all(p >= 0 for p in pos) and pos == sorted(pos)
        return all(cp in path for cp in checkpoints)

    constrained, used_c = optimum(
        [p for p in paths if admissible(p[2], p[1])])
    if _claim_json_values(claim) != [unconstrained, constrained]:
        return None
    all_lines = tuple(line for _row, line in arcs)
    steps = [
        DerivationStep(
            "route_enumeration",
            f"Enumerated all {len(paths)} vertex-simple {source}->{target} "
            f"paths over the exact listed arcs; unconstrained optimum "
            f"{unconstrained}.", all_lines, str(unconstrained["cost"])),
        DerivationStep(
            "route_constraints",
            f"Applied checkpoints {checkpoints} "
            f"({'listed order' if ordered else 'any order'}), resource "
            f"<= {resource_cap}, avoid {avoid}; constrained optimum "
            f"{constrained}.", all_lines, str(constrained["cost"])),
    ]
    return _confirmed("structured_route", steps,
                      computed=str(constrained["cost"]))


def _solve_offset_time(claim, lines, evidence_text):
    if "fictional timezone uses exactly these UTC periods" not in evidence_text:
        return None
    periods = []
    for row, line in _json_rows(lines):
        if isinstance(row, list) and len(row) == 3:
            if (not isinstance(row[0], str)
                    or not isinstance(row[1], str)
                    or type(row[2]) is not int
                    or not -24 * 60 <= row[2] <= 24 * 60):
                return None
            try:
                start = datetime.strptime(row[0], "%Y-%m-%dT%H:%MZ")
                end = datetime.strptime(row[1], "%Y-%m-%dT%H:%MZ")
            except ValueError:
                return None
            if start >= end:
                return None
            periods.append((start, end, row[2], line))
    if len(periods) > 128:
        return None
    readings = {}
    reading_lines = {}
    for line in lines:
        m = re.match(r"\s*-\s*(L\d+):\s*(\d{4}-\d{2}-\d{2}T\d{2}:\d{2})",
                     line.text)
        if m:
            if m.group(1) in readings:
                return None  # duplicate reading silently overwrote
            try:
                readings[m.group(1)] = datetime.strptime(
                    m.group(2), "%Y-%m-%dT%H:%M")
            except ValueError:
                return None
            reading_lines[m.group(1)] = line
    if len(readings) > 128:
        return None
    pair = re.search(r"Compare\s+(L\d+)\s+\(first\)\s+and\s+(L\d+)\s+\(second\)",
                     evidence_text)
    if (not periods or not readings or not pair
            or pair.group(1) == pair.group(2)
            or pair.group(1) not in readings
            or pair.group(2) not in readings):
        return None
    candidates: dict[str, list[datetime]] = {}
    for name, local in readings.items():
        found = []
        for start, end, offset, _line in periods:
            utc = local - timedelta(minutes=offset)
            if start <= utc < end:
                found.append(utc)
        candidates[name] = sorted(found)
    first, second = pair.group(1), pair.group(2)
    signed = sorted({int((b - a).total_seconds() // 60)
                     for a in candidates.get(first, [])
                     for b in candidates.get(second, [])})
    if not signed:
        order = "no valid pair"
    elif all(v > 0 for v in signed):
        order = "first strictly earlier"
    elif all(v < 0 for v in signed):
        order = "first strictly later"
    elif signed == [0]:
        order = "simultaneous"
    else:
        order = "no unique strict order"
    expected = [
        {name: [dt.strftime("%Y-%m-%dT%H:%MZ") for dt in candidates[name]]
         for name in sorted(candidates)},
        {"order": order, "signed_minutes": signed},
    ]
    if _claim_json_values(claim) != expected:
        return None
    src = tuple([p[3] for p in periods] +
                [reading_lines[n] for n in sorted(reading_lines)])
    steps = [DerivationStep(
        "offset_candidates",
        "Each local reading was inverted through every exact UTC period "
        f"(local = UTC + offset): {expected[0]}; pair {first}->{second} "
        f"gives signed minutes {signed} ({order}).", src,
        value=str(signed))]
    return _confirmed("structured_offset_time", steps, computed=str(signed))


# Boolean assertions: recursive descent over NOT/AND/OR/XOR/IMPLIES/IFF,
# COUNT[...] comparisons and variables.  No eval.
_BOOL_TOKEN = re.compile(
    r"COUNT|NOT|AND|OR|XOR|IMPLIES|IFF|>=|<=|=|\(|\)|\[|\]|,|\d+|[A-Z]")


class _BoolParser:
    def __init__(self, text, variables):
        if len(text) > 2000:
            raise ValueError("assertion too large")
        # findall alone silently dropped garbage ("A $ AND B" parsed
        # as A AND B); every non-space character must be a token.
        if _BOOL_TOKEN.sub("", text).strip():
            raise ValueError("garbage in assertion")
        self.tokens = _BOOL_TOKEN.findall(text)
        if len(self.tokens) > 512:
            raise ValueError("assertion too complex")
        self.pos = 0
        self.variables = variables

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, token=None):
        current = self.peek()
        if token is not None and current != token:
            raise ValueError(f"expected {token}, got {current}")
        self.pos += 1
        return current

    def parse(self):
        node = self.iff()
        if self.pos != len(self.tokens):
            raise ValueError("trailing tokens")
        return node

    def iff(self):
        node = self.implies()
        while self.peek() == "IFF":
            self.take()
            node = ("iff", node, self.implies())
        return node

    def implies(self):
        node = self.or_()
        if self.peek() == "IMPLIES":
            self.take()
            node = ("implies", node, self.implies())
        return node

    def or_(self):
        node = self.xor()
        while self.peek() == "OR":
            self.take()
            node = ("or", node, self.xor())
        return node

    def xor(self):
        node = self.and_()
        while self.peek() == "XOR":
            self.take()
            node = ("xor", node, self.and_())
        return node

    def and_(self):
        node = self.unary()
        while self.peek() == "AND":
            self.take()
            node = ("and", node, self.unary())
        return node

    def unary(self):
        if self.peek() == "NOT":
            self.take()
            return ("not", self.unary())
        return self.atom()

    def atom(self):
        token = self.peek()
        if token == "(":
            self.take()
            node = self.iff()
            self.take(")")
            return node
        if token == "COUNT":
            self.take()
            self.take("[")
            items = [self.iff()]
            while self.peek() == ",":
                self.take()
                items.append(self.iff())
            self.take("]")
            op = self.take()
            if op not in ("=", ">=", "<="):
                raise ValueError("bad COUNT comparison")
            number = self.take()
            if number is None or not number.isdigit() or len(number) > 4:
                raise ValueError("bad COUNT value")
            return ("count", op, items, int(number))
        if token in self.variables:
            self.take()
            return ("var", token)
        raise ValueError(f"unexpected token {token}")


def _bool_eval(node, assignment) -> bool:
    kind = node[0]
    if kind == "var":
        return bool(assignment[node[1]])
    if kind == "not":
        return not _bool_eval(node[1], assignment)
    if kind == "and":
        return _bool_eval(node[1], assignment) and _bool_eval(node[2], assignment)
    if kind == "or":
        return _bool_eval(node[1], assignment) or _bool_eval(node[2], assignment)
    if kind == "xor":
        return _bool_eval(node[1], assignment) != _bool_eval(node[2], assignment)
    if kind == "implies":
        return not _bool_eval(node[1], assignment) or _bool_eval(node[2], assignment)
    if kind == "iff":
        return _bool_eval(node[1], assignment) == _bool_eval(node[2], assignment)
    if kind == "count":
        total = sum(_bool_eval(item, assignment) for item in node[2])
        return {"=": total == node[3], ">=": total >= node[3],
                "<=": total <= node[3]}[node[1]]
    raise ValueError(kind)


def _solve_boolean(claim, lines, evidence_text):
    if "Boolean variables" not in evidence_text:
        return None
    vm = re.search(r"Boolean variables\s+(\[[^]]*\])", evidence_text)
    if not vm:
        return None
    try:
        variables = _strict_json(vm.group(1))
    except ValueError:
        return None
    if (not isinstance(variables, list) or not 1 <= len(variables) <= 8
            or not all(isinstance(v, str) and len(v) == 1
                       and "A" <= v <= "Z" for v in variables)
            or len(set(variables)) != len(variables)):
        return None
    assertions = []
    seen_names = set()
    for line in lines:
        m = re.match(r"\s*-\s*(S\d+):\s*(.+)$", line.text)
        if m:
            if m.group(1) in seen_names:
                return None
            seen_names.add(m.group(1))
            try:
                assertions.append((m.group(1),
                                   _BoolParser(m.group(2), variables).parse(),
                                   line))
            except (ValueError, RecursionError):
                return None
    if not assertions or len(assertions) > 12:
        return None
    assignments = [
        dict(zip(variables, bits))
        for bits in __import__("itertools").product((0, 1), repeat=len(variables))]

    def satisfiable(subset) -> bool:
        return any(all(_bool_eval(node, a) for _name, node, _l in subset)
                   for a in assignments)

    consistent = satisfiable(assertions)
    minimal = []
    for size in range(1, len(assertions) + 1):
        for subset in combinations(assertions, size):
            if satisfiable(subset):
                continue
            if all(satisfiable([x for x in subset if x is not item])
                   for item in subset):
                minimal.append(sorted(name for name, _n, _l in subset))
    minimal.sort(key=lambda x: (len(x), x))
    repairs = []
    for size in range(0, len(assertions) + 1):
        for removed in combinations(assertions, size):
            kept = [a for a in assertions if a not in removed]
            if satisfiable(kept):
                repairs.append(sorted(name for name, _n, _l in removed))
        if repairs:
            minimum = size
            break
    expected = [
        {"consistent": consistent,
         "minimal_inconsistent_subsets": minimal},
        {"all_minimum_repairs": sorted(repairs),
         "minimum_removed": minimum},
    ]
    if _claim_json_values(claim) != expected:
        return None
    src = tuple(line for _name, _node, line in assertions)
    steps = [DerivationStep(
        "boolean_enumeration",
        f"Enumerated all {len(assignments)} assignments over {variables} "
        f"against the exact assertion rows; consistent={consistent}, "
        f"minimal inconsistent subsets={minimal}, minimum repairs="
        f"{sorted(repairs)}.", src, value=str(minimum))]
    return _confirmed("structured_boolean", steps, computed=str(minimum))


_STRUCTURED = (_solve_numeric_pipeline, _solve_route,
               _solve_offset_time, _solve_boolean)


def verify_with_derivation(claim, evidence) -> DerivationResult:
    """Confirm only with a complete trace to exact evidence lines."""
    claim = _plain_str(claim, _MAX_CLAIM_CHARS)
    if claim is None or not claim.strip():
        return _unknown("claim missing or too large")
    lines = _lines(evidence)
    if lines is None or not any(line.text.strip() for line in lines):
        return _unknown("evidence missing or too large")
    evidence_text = "\n".join(line.text for line in lines)

    literal_status = "unknown"
    try:
        status, snippets, _ = verify_against_evidence(claim, evidence_text)
        literal_status = status.value
        if status is AnswerStatus.CONFIRMED and snippets:
            matched: list[SourceLine] = []
            complete = True
            norm_lines = [_norm(line.text) for line in lines]
            for snippet in snippets:
                # Literal snippets are "claim ← exact evidence line".
                # Every snippet must map to exactly one full evidence
                # line: a substring hit on the first of several lines,
                # or a silently unmapped snippet, is not an exact trace.
                if not isinstance(snippet, str) or "←" not in snippet:
                    complete = False
                    break
                norm_snippet = _norm(snippet.split("←", 1)[1].strip())
                hits = [line for line, norm_line
                        in zip(lines, norm_lines)
                        if norm_snippet and norm_snippet == norm_line]
                if len(hits) != 1:
                    complete = False
                    break
                if hits[0] not in matched:
                    matched.append(hits[0])
            if complete and matched:
                return _confirmed(
                    "literal", [DerivationStep(
                        "literal_exact",
                        "Literal verifier confirmed every exact claim; "
                        "snippets map to these exact source lines.",
                        tuple(matched))],
                    literal_status=literal_status)
    except ValueError:
        literal_status = "unknown"
    except Exception:
        return _unknown("literal verifier error", literal_status)

    for solver in _STRUCTURED:
        try:
            result = solver(claim, lines, evidence_text)
        except Exception:
            result = None
        if result is not None:
            result = DerivationResult(
                status=result.status, steps=result.steps,
                source_lines=result.source_lines,
                computed_value=result.computed_value,
                literal_status=literal_status, method=result.method)
            return result
    # Arithmetic/paraphrase confirm one claim, not one leaf of a
    # compound JSON answer: ignoring the other values false-confirmed
    # distorted structured claims on the frozen 3,150 set.
    if "`" in claim or "{" in claim or "[" in claim:
        return _unknown(
            "compound claim needs a complete structured derivation",
            literal_status)
    for attempt in (_arithmetic, _date_duration, _paraphrase):
        try:
            result = attempt(claim, lines)
        except Exception:
            result = None
        if result is not None:
            return DerivationResult(
                status=result.status, steps=result.steps,
                source_lines=result.source_lines,
                computed_value=result.computed_value,
                literal_status=literal_status, method=result.method)
    return _unknown(
        "no complete derivation traces to exact source lines",
        literal_status)
