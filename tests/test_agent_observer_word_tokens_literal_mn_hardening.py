"""Central word_tokens migration + literal-layer Mn-split labels.

Probe 2026-12-16 ~17:05 CET: agent_v6 _stems and observer _tokens
kept local copies of the mark-continuation token regex; parity
against core.text_utils.word_tokens on an 18-string corpus (Latin
+ Mn, Indic Mn/Mc, Thai, CJK, Cyrillic + Mn, diacritics, fullwidth,
invisibles) was 0 diffs, so both migrate to the central helper
with their own semantics unchanged (agent: invisible-drop,
stray-Mn join, 6-char truncation, Wide/Fullwidth grams; observer:
fold, short-stopwords, 1-char Wide/Fullwidth, Thai single dropped).

The literal layer (answer_verifier) still split Mn/precomposed-
accent label words past every word list: evidence "n\\u0301ot /
pl\\u0301anned / ma\\u0301ximum / бо\\u0301льше / re\\u0301portedly
450", answer "fi\\u0301ve" against six-evidence and "450
ты\\u0301сяч" all confirmed a plain claim (12 bypasses in the red
probe); plain без/without/nicht and höchstens/mindestens also
confirmed here while derivation/graphrag already negated/bounded
them.  Fix: NFC + fold a token back to its known label when its
mark-stripped form is one (qualifier/bound/unit/cardinal/month/
direction), in _normalise and extract_claims alike; content words
keep exact marks (café precomposed == decomposed, März likewise).
"""
import pytest

from core.adaptive_answer import AnswerStatus
from core.agent_v6 import _stems
from core.answer_verifier import extract_claims, verify_against_evidence
from core.observer import _tokens
from core.text_utils import word_token_spans, word_tokens

CORPUS = [
    "hello world café résumé naïve",
    "cafe\u0301 re\u0301sume\u0301 fi\u0301ve Ma\u0301rch",
    "भाषा हिन्दी বাংলা தமிழ் తెలుగు ಕನ್ನಡ",
    "กินข้าว สวัสดี",
    "猫が好き 犬 한 あ",
    "привет н\u0301е б\u0301ез Київ ёлка",
    "İstanbul Straße März höchstens über",
    "hello_world x9 abc123",
    "\u093eabc \u0301leading mark",
    "ｆｕｌｌｗｉｄｔｈ Ｖ１２",
]


@pytest.mark.parametrize("text", CORPUS)
def test_word_token_spans_match_word_tokens(text):
    spans = word_token_spans(text)
    assert [word for word, _, _ in spans] == word_tokens(text)
    assert all(text[start:end] == word for word, start, end in spans)


def test_agent_stems_semantics_preserved():
    # 6-char truncation, invisible-drop, stray-Mn join, Wide grams.
    assert _stems("бюджет города 2026") == {"бюджет", "города", "2026"}
    assert _stems("bud\u200bget") == {"budget"}
    assert _stems("б\u0301ез") == {"без"}
    assert _stems("café résumé") == {"café", "résumé"}
    assert _stems("cafe\u0301") == _stems("café")
    assert {"猫", "好き", "猫が", "が好"} <= _stems("猫が好き")
    assert _stems("भाषा বাংলা") == {"भाषा", "বাংলা"}
    assert _stems("a b c 1 2") == set()  # under the length floor


def test_observer_tokens_semantics_preserved():
    # Fold, short-stopwords, 1-char Wide/Fullwidth, Thai single dropped.
    assert _tokens("café März") == {"cafe", "marz"}
    assert _tokens("не ИИ AI") == {"ии", "ai"}
    assert _tokens("猫 犬 a я 1") == {"猫", "犬"}
    assert _tokens("กินข้าว") == {"กินข้าว"}
    assert _tokens("ก") == set()
    assert _tokens("भाषा বাংলা") == {"भाषा", "বাংলা"}


def _confirms(answer, evidence):
    try:
        status, _, _ = verify_against_evidence(answer, evidence)
    except ValueError:
        return False
    return status is AnswerStatus.CONFIRMED


@pytest.mark.parametrize("evidence", [
    "canon holds n\u0301ot 450 answers",
    "canon holds ńot 450 answers",          # precomposed twin
    "pl\u0301anned canon holds 450 answers",
    "ma\u0301ximum 450 answers in canon",
    "ne\u0301ver 450 answers in canon",
    "witho\u0301ut 450 answers in canon",
    "without 450 answers in canon",          # plain, derivation parity
    "re\u0301portedly 450 answers in canon",
    "fo\u0301rmerly 450 answers in canon",
    "price fe\u0301ll 450 answers",
    "hö\u0301chstens 450 answers in canon",
    "höchstens 450 answers in canon",        # plain German bound
    "mindestens 450 answers in canon",
])
def test_literal_mn_split_qualifier_evidence_abstains(evidence):
    answer = ("price 450 answers" if evidence.startswith("price")
              else "450 answers in canon")
    assert not _confirms(answer, evidence)


@pytest.mark.parametrize("evidence", [
    "б\u0301ез 450 ответов в каноне",
    "без 450 ответов в каноне",
    "н\u0301е 450 ответов в каноне",
    "бо\u0301льше 450 ответов в каноне",
    "450 ты\u0301сяч ответов в каноне",
])
def test_literal_mn_split_qualifier_evidence_abstains_ru(evidence):
    assert not _confirms("450 ответов в каноне", evidence)


def test_literal_mn_split_answer_side_and_both_sides():
    assert not _confirms("n\u0301ot 450 answers in canon",
                         "canon holds 450 answers")
    # The same qualifier on both sides still confirms.
    assert _confirms("n\u0301ot 450 answers in canon",
                     "canon holds n\u0301ot 450 answers")
    assert _confirms("not 450 answers in canon",
                     "canon holds n\u0301ot 450 answers")


def test_literal_mn_split_cardinal_and_month():
    assert not _confirms("fi\u0301ve answers and code 777",
                         "six answers and code 777")
    assert not _confirms("fíve answers and code 777",
                         "six answers and code 777")
    assert _confirms("fi\u0301ve answers and code 777",
                     "five answers and code 777")
    assert _confirms("five answers and code 777",
                     "fi\u0301ve answers and code 777")
    assert extract_claims("fi\u0301ve answers") == ("5",)
    assert _confirms("5 Ma\u0301rch 2026 answers 450",
                     "5 March 2026 answers 450")
    assert not _confirms("5 Ma\u0301rch 2026 answers 450",
                         "5 April 2026 answers 450")
    assert _confirms("5 ма\u0301рта 2026 ответов 450",
                     "5 марта 2026 ответов 450")
    assert not _confirms("пя\u0301ть ответов код 777",
                         "шесть ответов код 777")
    assert _confirms("пя\u0301ть ответов код 777",
                     "пять ответов код 777")


def test_literal_honest_accented_spellings_confirm():
    # café precomposed == decomposed, anchor and quoted alike.
    assert _confirms("450 cafe\u0301 answers", "450 café answers")
    assert _confirms("450 café answers", "450 cafe\u0301 answers")
    assert _confirms("He said «cafe\u0301 open» 450 answers",
                     "He said «café open» 450 answers")
    assert _confirms("450 answers in Ma\u0308rz",
                     "450 answers in März")
    assert _confirms("450 answers in März", "450 answers in März")
    # Mn-split unit/percent fold to the unit they read as.
    assert _confirms("450 kg answers", "450 k\u0301g answers")
    assert not _confirms("450 k\u0301g answers", "450 g answers")
    assert _confirms("450 pe\u0301rcent answers",
                     "450 percent answers")
