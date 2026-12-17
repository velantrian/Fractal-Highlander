"""Writer must match models: Mc-virama/VS/Me twins and phantom names.

experience/models already refuses these on the normal path, but the
writer is the last boundary before durable graph writes and a
model_construct caller bypasses the models. Before this hardening
"proj" + U+A9C0 (Mc virama), "proj" + U+FE0F (variation selector),
"proj" + U+0488 (Me enclosing mark) and punctuation-only "..."/"$"
minted parallel Project/Repo/File identities and provenance tags,
and the context hash partitioned the twin from the honest spelling.
"""
import asyncio
from types import SimpleNamespace

import pytest

from experience.models import (
    ExperienceIngestRequest,
    ToolCallEvent,
    ToolCallProvenance,
)
from experience.writer import (
    build_experience_provenance_envelope,
    compute_context_hash,
    ingest_experience,
)

# Mc virama, variation selector, Me enclosing mark: render as nothing
# (or only restyle the base) after a letter.
_TWIN_GLYPHS = ["\ua9c0", "\ua953", "\ufe0f", "\u0488"]


class _Driver:
    def __init__(self):
        self.calls = []

    async def execute_query(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return SimpleNamespace(records=[])


def _req(**kw):
    base = dict(
        goal="g", tool_calls=[], test_runs=[], errors=[], affected_files=[],
        stack={}, quality_score=None, duration_ms=None, started_at=None,
        ended_at=None, task_type="t", project=None, repo=None, branch=None,
        commit=None, error_type=None, provenance=None, status="success",
        run_id="r-1",
    )
    base.update(kw)
    return ExperienceIngestRequest.model_construct(**base)


def _run(req):
    driver = _Driver()
    result = asyncio.run(
        ingest_experience(SimpleNamespace(driver=driver), req))
    return result, driver


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
@pytest.mark.parametrize("kw", [
    {"project": "proj{g}"}, {"repo": "repo{g}"}, {"branch": "main{g}"},
    {"run_id": "run{g}"}, {"affected_files": ["a{g}.py"]},
])
def test_twin_glyph_identity_refused_before_writes(glyph, kw):
    kw = {k: ([v.format(g=glyph) for v in val] if isinstance(val, list)
              else val.format(g=glyph)) for k, val in kw.items()}
    driver = _Driver()
    with pytest.raises(ValueError):
        asyncio.run(ingest_experience(SimpleNamespace(driver=driver),
                                      _req(**kw)))
    assert driver.calls == []


@pytest.mark.parametrize("kw", [
    {"project": "..."}, {"repo": "___"}, {"branch": "$"},
    {"affected_files": ["..."]}, {"task_type": "---"},
])
def test_punctuation_only_identity_refused_before_writes(kw):
    driver = _Driver()
    with pytest.raises(ValueError):
        asyncio.run(ingest_experience(SimpleNamespace(driver=driver),
                                      _req(**kw)))
    assert driver.calls == []


def _envelope_with_tags(capabilities):
    tool_prov = ToolCallProvenance.model_construct(
        version="tool-provenance-v0", provenance_state="unknown",
        canonical_tool_id=None, tool_version=None, tool_schema_digest=None,
        capabilities=capabilities, permission_scope=[], trace_id=None,
        parent_span_id=None,
    )
    call = ToolCallEvent.model_construct(
        tool="t", args=None, exit_code=0, duration_ms=0, command=None,
        stdout=None, stderr=None, provenance=tool_prov,
    )
    return build_experience_provenance_envelope(_req(tool_calls=[call]))


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
def test_twin_glyph_capability_tag_refused(glyph):
    with pytest.raises(ValueError):
        _envelope_with_tags(["read" + glyph])


@pytest.mark.parametrize("tag", ["...", "$", "\ua9c0", "\ufe0f"])
def test_phantom_capability_tag_refused(tag):
    with pytest.raises(ValueError):
        _envelope_with_tags([tag])


@pytest.mark.parametrize("glyph", _TWIN_GLYPHS)
def test_context_hash_twin_matches_honest(glyph):
    honest = compute_context_hash(_req(repo="café", stack={"python": "3"}))
    twin = compute_context_hash(
        _req(repo="café" + glyph, stack={"python" + glyph: "3"}))
    assert honest == twin


def test_honest_identities_still_pass():
    # Emoji presentation (VS after a symbol), dotted/slashed branch and
    # relative path keep working; only letter/digit twins are refused.
    result, driver = _run(_req(
        project="☀️ café", branch="feat/x-1.2",
        affected_files=["../x.py"], repo="https://example.com/a/b",
    ))
    assert result["run_id"] == "r-1"
    assert driver.calls
    envelope = _envelope_with_tags(["read", "write"])
    assert envelope["tool_calls"][0]["capabilities"] == ["read", "write"]
