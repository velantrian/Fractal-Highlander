"""Claude Duet hardening (2026-12-15): verifier units/currency, quote
qualifiers, ordinal claims, quadratic blow-up, event-loop blocking, and
create_batch dimension consistency. Each case was reproduced on the
highlander-improved package before the fix.
"""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import core.answer_verifier as av
import core.embeddings as emb
import core.graphiti_client as gc
from core.adaptive_answer import (
    AnswerStatus, Route, RouteDecision, VerificationLedger, verify_in_background,
)
from core.answer_verifier import make_evidence_verifier, verify_against_evidence


def _confirmed(answer, evidence):
    try:
        verify_against_evidence(answer, evidence)
        return True
    except ValueError:
        return False


# --- units / currency are part of the claim -------------------------------

@pytest.mark.parametrize("answer,evidence", [
    ("Вес посылки 12 кг.", "Вес посылки 12 г."),
    ("Задержка ответа 12 мс.", "Задержка ответа 12 с."),
    ("Длина маршрута 12 км.", "Длина маршрута 12 м."),
    ("Цена подписки $12.", "Цена подписки €12."),
    ("Цена подписки 12 €.", "Цена подписки 12 ₽."),
    ("Цена подписки $12.", "Цена подписки 12 баллов."),
    ("Цена подписки до $450.", "Цена подписки $450."),
])
def test_different_unit_or_currency_abstains(answer, evidence):
    assert not _confirmed(answer, evidence)


@pytest.mark.parametrize("text", [
    "Вес посылки 12 кг.", "Цена подписки $12.", "Задержка ответа 12 мс.",
    "Цена подписки до $450.", "Около $450 стоила подписка.",
    "Ответов в каноне 450.",
])
def test_same_unit_verbatim_still_confirms(text):
    assert _confirmed(text, text)


# --- quotes carry the full qualifier signature ----------------------------

@pytest.mark.parametrize("evidence", [
    "Раньше девиз проекта был «рост из малого».",
    "Девиз «рост из малого» отменён.",
    "Возможно, девиз проекта будет «рост из малого».",
    "Планируется девиз «рост из малого».",
    "Если бы девиз был «рост из малого», было бы лучше.",
    "Девиз проекта не «рост из малого».",
])
def test_qualified_quote_does_not_support_plain_quote(evidence):
    assert not _confirmed("Девиз проекта «рост из малого».", evidence)


def test_plain_quote_verbatim_still_confirms():
    text = "Девиз проекта «рост из малого»."
    assert _confirmed(text, text)


# --- a number glued to a word suffix is its own claim ---------------------

def test_ordinal_adjective_is_not_the_bare_count():
    assert not _confirmed("Это 5-летний контракт.", "Это контракт на 5 лет.")
    assert _confirmed("Это 5-летний контракт.", "Это 5-летний контракт.")
    assert _confirmed("Команда заняла 3-е место.", "Команда заняла 3-е место.")


# --- performance ----------------------------------------------------------

def test_many_equal_numbers_in_one_evidence_sentence_is_not_quadratic():
    start = time.perf_counter()
    with pytest.raises(ValueError):
        verify_against_evidence("1 " * 20000, "1 " * 20000)
    # 35.7 s before the fix on the reference machine, ~0.3 s after.
    assert time.perf_counter() - start < 5.0


def test_sentence_label_memo_is_dropped_after_each_call():
    verify_against_evidence("Ответов в каноне 450.", "Ответов в каноне 450.")
    assert av._SENTENCE_LABEL_CACHE == {}


# --- the evidence verifier must not block the event loop ------------------

@pytest.mark.asyncio
async def test_slow_evidence_check_times_out_as_unknown_without_blocking(monkeypatch):
    def slow_verify(answer_text, evidence_text):
        time.sleep(1.0)  # stands in for a CPU-heavy check
        return AnswerStatus.CONFIRMED, ("x",), None

    monkeypatch.setattr(av, "verify_against_evidence", slow_verify)
    ledger = VerificationLedger()
    envelope = ledger.submit(
        "Ответов 450.",
        RouteDecision(Route.FAST_WITH_BACKGROUND_CHECK, ("exact_fact_or_recall",)))
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    tick_task = asyncio.create_task(ticker())
    start = time.perf_counter()
    result = await verify_in_background(
        ledger, envelope, make_evidence_verifier("Ответов 450."),
        timeout_seconds=0.2)
    elapsed = time.perf_counter() - start
    tick_task.cancel()
    assert result.status is AnswerStatus.UNKNOWN
    assert elapsed < 0.8          # the timeout fired, not the 1 s check
    assert ticks >= 5             # the loop kept serving other work
    await asyncio.sleep(1.0)      # let the worker thread finish
    assert ledger.get(envelope.answer_id).status is AnswerStatus.UNKNOWN


# --- create_batch: one dimension rule for every returned vector ------------

class _FakeEmbeddings:
    def __init__(self, dims):
        self.dims = dims

    async def create(self, input, model):
        return NS(data=[NS(index=i, embedding=[0.5] * self.dims[t])
                        for i, t in enumerate(input)])


@pytest.fixture
def fake_provider(monkeypatch, tmp_path: Path):
    def install(dims):
        monkeypatch.setattr(emb, "_cache", emb.EmbeddingCache(
            max_size=100, cache_file=tmp_path / "cache.json"))
        # get_async_client re-reads env and only reuses _aclient when its
        # identity digest matches the current OPENAI_* identity
        # (stale-identity hardening): bless the fake under a test key.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-duet")
        for var in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(emb, "_aclient", NS(embeddings=_FakeEmbeddings(dims)))
        monkeypatch.setattr(emb, "_aclient_identity",
                            emb._client_identity("sk-test-duet", "", "", ""))
    return install


@pytest.mark.asyncio
async def test_create_batch_rejects_mixed_dimensions(fake_provider):
    fake_provider({"a": 3, "b": 4})
    # Fail-closed either way: the embeddings layer now filters mixed
    # dimensions to None first (incomplete batch), the embedder's own
    # dimension-mismatch guard remains for direct vectors.
    with pytest.raises(RuntimeError,
                       match="incomplete embedding batch|dimension mismatch"):
        await gc.CustomEmbedder().create_batch(["a", "b"])


@pytest.mark.asyncio
async def test_create_list_embeds_only_the_returned_text(fake_provider):
    # create(list) returns the first vector only; the discarded second
    # text is not embedded, so its dimension cannot fail the request.
    # Mixed dimensions remain rejected by create_batch (test above).
    fake_provider({"a": 3, "b": 4})
    out = await gc.CustomEmbedder().create(["a", "b"])
    assert len(out) == 3


@pytest.mark.asyncio
async def test_create_batch_same_dimensions_still_returns(fake_provider):
    fake_provider({"a": 3, "b": 3})
    out = await gc.CustomEmbedder().create_batch(["a", "b"])
    assert [len(v) for v in out] == [3, 3]
