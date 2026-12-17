"""Musical-stem twins + currency phantoms in remaining identity surfaces.

Probed 2026-12-16 ~02:24 CET: core/embeddings and experience
models/writer kept a seven-glyph Mc-virama set, so the musical stems
U+1D165/U+1D16D minted invisible twins ("text-emb"+stem split the
embedding model partition, "owner"/"run"+stem split experience
identity). Experience identifier checks counted every S category as a
visible base, so bare "$"/"€"/"+"/"^" attested a phantom run/tool id,
Config secrets were probed and deliberately left alone: a
symbol-only passphrase is a considered legal case there. Prose stays
prose: embedding text "$"/"..." is still embeddable content.
"""
import asyncio
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from core import embeddings as e
from core.config import DatabaseSettings
from experience.models import ExperienceIngestRequest, ToolCallEvent
from experience.writer import ingest_experience

STEMS = ["\U0001d165", "\U0001d16d"]
PHANTOMS = ["$", "€", "£", "+", "~", "|", "^", "`"]


@pytest.mark.parametrize("stem", STEMS)
def test_embedding_model_and_key_stem_twin_refused(stem):
    with pytest.raises(ValueError):
        e._validate_model("text-emb" + stem)
    with pytest.raises(ValueError):
        e._validate_key("abc123|text-emb" + stem)


@pytest.mark.parametrize("stem", STEMS)
@pytest.mark.parametrize("field", ["run_id", "task_type", "branch"])
def test_experience_identifier_stem_twin_refused(stem, field):
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(**{field: "owner" + stem})
    with pytest.raises(ValidationError):
        ToolCallEvent(tool="shell" + stem)


@pytest.mark.parametrize("stem", STEMS)
def test_writer_run_id_stem_twin_refused_before_writes(stem):
    req = ExperienceIngestRequest.model_construct(
        run_id="run" + stem, task_type="t", goal="g", tool_calls=[],
        test_runs=[], errors=[], affected_files=[], stack={},
        quality_score=None, duration_ms=None, started_at=None,
        ended_at=None, project=None, repo=None, branch=None,
        commit=None, error_type=None, provenance=None, status="success",
    )

    class _Driver:
        calls = []

        async def execute_query(self, query, **kwargs):
            self.calls.append(query)
            return SimpleNamespace(records=[])

    driver = _Driver()
    with pytest.raises(ValueError):
        asyncio.run(ingest_experience(SimpleNamespace(driver=driver), req))
    assert driver.calls == []


@pytest.mark.parametrize("phantom", PHANTOMS)
def test_experience_currency_phantom_identifier_refused(phantom):
    with pytest.raises(ValidationError):
        ExperienceIngestRequest(run_id=phantom)
    with pytest.raises(ValidationError):
        ToolCallEvent(tool=phantom)


@pytest.mark.parametrize("value", ["$100", "100€", "☀", "❤", "café",
                                   "Велан", "का", "42", "u-1"])
def test_legitimate_identities_and_secrets_kept(value):
    assert ExperienceIngestRequest(run_id=value).run_id == value
    assert DatabaseSettings(neo4j_password=value).neo4j_password.get_secret_value() == value


def test_embedding_prose_currency_stays_embeddable():
    assert e._normalise("$") == "$"
    assert e._normalise("...") == "..."
