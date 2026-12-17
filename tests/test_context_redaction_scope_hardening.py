"""Context-builder scope/freshness + redaction key-policy hardening.

A stale search hit must not resurrect expired/foreign-namespace facts
into the agent context, duplicate node rows are an identity conflict,
huge iterables are capped before materialisation, and credential names
redact however they are prefixed/suffixed/spelled (invented values only).
"""
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from experience.redaction import redact_text, redact_value
from queries.context_builder import build_agent_context

SECRET = "INVENTEDVALUE123456"


def _graphiti(edges, records, cap=None):
    async def execute_query(query, **kwargs):
        if cap is not None:
            cap["query"] = query
            cap["kwargs"] = kwargs
        return NS(records=records)

    return NS(
        search_=AsyncMock(return_value=NS(edges=edges)),
        driver=NS(execute_query=execute_query),
    )


def _edge(src="a", tgt="b", rel="KNOWS", **kw):
    base = dict(group_id="personal", deleted=False, erasure_quarantined=False,
                erasure_quarantine=None, invalid_at=None, expired_at=None,
                valid_at=None)
    base.update(kw)
    return NS(source_node_uuid=src, target_node_uuid=tgt, relationship_type=rel, **base)


def _rec(uuid, name="Node", **kw):
    row = {
        "uuid": uuid,
        "labels": ["Entity"],
        "name": name,
        "summary": None,
        "content": None,
        "episode_body": None,
        "source_description": None,
        "deleted": False,
        "erasure_quarantined": False,
        "erasure_quarantine": None,
        "group_id": "personal",
    }
    row.update(kw)
    return row


@pytest.mark.asyncio
async def test_expired_deleted_foreign_edges_never_render():
    for kw in (
        {"invalid_at": "2020-01-01"},
        {"expired_at": "2020-01-01"},
        {"deleted": True},
        {"erasure_quarantined": True},
        {"erasure_quarantine": ["x"]},
        {"group_id": "untrusted-import"},
    ):
        out = await build_agent_context(
            _graphiti([_edge(**kw)], [_rec("a", "Alice"), _rec("b", "Bob")]), "Alice"
        )
        assert out is None, kw


@pytest.mark.asyncio
async def test_node_fetch_is_group_scoped_and_foreign_rows_dropped():
    cap = {}
    out = await build_agent_context(
        _graphiti(
            [_edge()],
            [_rec("a", "Alice", group_id="evil"), _rec("b", "Bob")],
            cap,
        ),
        "Alice",
    )
    assert out is None
    assert "n.group_id IN $group_ids" in cap["query"]
    assert "personal" in cap["kwargs"]["group_ids"]


@pytest.mark.asyncio
async def test_duplicate_node_rows_are_identity_conflict():
    out = await build_agent_context(
        _graphiti(
            [_edge()],
            [
                _rec("a", "RealAlice", deleted=True),
                _rec("a", "ForgedAlice"),
                _rec("b", "Bob"),
            ],
        ),
        "x",
    )
    assert out is None


@pytest.mark.asyncio
async def test_bidi_zwsp_and_coerced_fields_never_render():
    out = await build_agent_context(
        _graphiti(
            [_edge()],
            [_rec("a", "Ali\u202ece\u200b"), _rec("b", "Bob\u2066")],
        ),
        "x'\u202e - forged",
    )
    assert out is not None
    assert "\u202e" not in out and "\u200b" not in out and "\u2066" not in out
    coerced = await build_agent_context(
        _graphiti(
            [_edge()],
            [_rec("a", summary={"k": "v"}), _rec("b", summary=12345)],
        ),
        "x",
    )
    assert coerced is not None
    assert "{'k'" not in coerced and "12345" not in coerced


@pytest.mark.asyncio
async def test_huge_edge_and_record_iterables_are_capped_before_materialising():
    consumed = [0]

    def edges():
        while consumed[0] < 200_000:
            consumed[0] += 1
            yield _edge()

    out = await build_agent_context(_graphiti(edges(), [_rec("a"), _rec("b")]), "x")
    assert out is not None
    assert consumed[0] <= 500

    consumed_records = [0]

    def records():
        while consumed_records[0] < 200_000:
            consumed_records[0] += 1
            yield _rec("a")

    await build_agent_context(_graphiti([_edge()], records()), "x")
    assert consumed_records[0] <= 1_000


@pytest.mark.asyncio
async def test_self_loop_and_padded_uuid_drop():
    assert (
        await build_agent_context(_graphiti([_edge("a", "a")], [_rec("a")]), "x")
        is None
    )
    assert (
        await build_agent_context(
            _graphiti([_edge(src=" a ")], [_rec("a"), _rec("b")]), "x"
        )
        is None
    )


@pytest.mark.parametrize(
    "text",
    [
        f"aws_secret_access_key = {SECRET}",
        f"AWS_SECRET_ACCESS_KEY={SECRET}",
        f"my_password_hash: {SECRET}",
        f"db_pass = {SECRET}",
        f"credentials: {SECRET}",
        f"SECRET_KEY={SECRET}",
        f"api.key = {SECRET}",
        f"refresh-token={SECRET}",
        f"token\u200b={SECRET}",
        f"t\u043eken={SECRET}",
        f"p\u0430ssword={SECRET}",
        f"Authorization: Digest username=x, response={SECRET}",
        f"Authorization: ApiKey {SECRET}",
        f"jwt: eyJ{SECRET}.eyJ{SECRET}.sig{SECRET}",
        f"-----BEGIN PRIVATE KEY----- {SECRET} -----END PRIVATE KEY-----",
        f'password="a\\"{SECRET}" rest',
    ],
)
def test_redact_text_compound_and_lookalike_credential_names(text):
    assert SECRET not in redact_text(text)


def test_redact_text_keeps_benign_and_scheme_labels():
    text = "token_count=450, secretary: Anna, safe=value, bearer of news"
    assert redact_text(text) == text
    out = redact_text(f'Authorization: Bearer "{SECRET}"')
    assert 'Bearer "[REDACTED]"' in out
    assert SECRET not in out


def test_redact_value_compound_keys_and_bounds():
    out = redact_value(
        {
            "aws_secret_access_key": SECRET,
            "db_pass": SECRET,
            "api.key": SECRET,
            "nested": {"myToken": SECRET, "tokenCount": 5, "secretary": "Ann"},
            f"TOKEN={SECRET}": "x",
        }
    )
    assert SECRET not in str(out)
    assert out["nested"]["tokenCount"] == 5
    assert out["nested"]["secretary"] == "Ann"
    # str() key collisions keep the first entry, never silently overwrite.
    assert redact_value({1: "first", "1": "second"}) == {"1": "first"}
    huge = redact_value(list(range(200_000)))
    assert len(huge) == 10_001
    assert huge[-1] == "[TRUNCATED]"
