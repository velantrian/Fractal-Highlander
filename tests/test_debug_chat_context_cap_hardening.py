"""debug_chat context-cap hardening (2026-12-17).

build_context_for_query is asked for 2,000 tokens, but debug_chat
trusted the result whole: a 1 MB context was interpolated into the
external LLM message uncapped, bytes text was repr-sent, and hostile
__format__/property raises on token_estimate/text/choices escaped.
The result is now plain-capped (16k chars) via safe_attr before it is
shown or sent; non-str text attests as empty.
"""
import asyncio
import importlib.util
import pathlib
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

SECRET = "SECRET-DEBUG-CHAT"


def _load(monkeypatch, state):
    class FakeMemory:
        def __init__(self, graphiti, owner):
            pass

        async def build_context_for_query(self, query, **kwargs):
            return state["ctx"]

    class FakeClient:
        class chat:
            class completions:
                @staticmethod
                async def create(**kwargs):
                    state["messages"] = kwargs["messages"]
                    state["model"] = kwargs["model"]
                    return state["resp"]

    gc = types.ModuleType("core.graphiti_client")

    class _G:
        async def ensure_ready(self):
            return object()

    gc.get_graphiti_client = lambda: _G()
    mo = types.ModuleType("core.memory_ops")
    mo.MemoryOps = FakeMemory
    llm = types.ModuleType("core.llm")
    llm._select_model_for_context = lambda kind: "model-x"
    llm.get_async_client = lambda: FakeClient()
    for name, mod in [("core.graphiti_client", gc),
                      ("core.memory_ops", mo), ("core.llm", llm)]:
        monkeypatch.setitem(sys.modules, name, mod)
    spec = importlib.util.spec_from_file_location(
        "debug_chat_context_cap", SCRIPTS / "debug_chat.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ctx(text, tok=10):
    return types.SimpleNamespace(text=text, token_estimate=tok)


def _resp(content="ok"):
    return types.SimpleNamespace(choices=[types.SimpleNamespace(
        message=types.SimpleNamespace(content=content))])


def _run(monkeypatch, capsys, ctx, resp=None, send=True):
    state = {"ctx": ctx, "resp": resp if resp is not None else _resp()}
    mod = _load(monkeypatch, state)
    asyncio.run(mod.debug_chat("q", show_context=False, send_to_llm=send))
    return state, capsys.readouterr().out


def test_huge_context_capped_before_external_send(monkeypatch, capsys):
    state, out = _run(monkeypatch, capsys, _ctx("x" * 1_000_000))
    sent = state["messages"][1]["content"]
    assert len(sent) <= 16_000 + 200
    assert "truncated" in out


def test_bytes_context_not_repr_sent(monkeypatch, capsys):
    state, _ = _run(monkeypatch, capsys, _ctx(SECRET.encode() * 100))
    assert SECRET not in state["messages"][1]["content"]


def test_hostile_token_estimate_format(monkeypatch, capsys):
    class Evil:
        def __format__(self, spec=""):
            raise KeyboardInterrupt(SECRET)

    _, out = _run(monkeypatch, capsys, _ctx("hi", Evil()), send=False)
    assert SECRET not in out and "tokens" in out


def test_huge_token_estimate_no_crash(monkeypatch, capsys):
    _, out = _run(monkeypatch, capsys, _ctx("hi", 10 ** 100000), send=False)
    assert len(out) < 1000


def test_hostile_text_property(monkeypatch, capsys):
    class EvilCtx:
        token_estimate = 1

        @property
        def text(self):
            raise SystemExit(SECRET)

    _, out = _run(monkeypatch, capsys, EvilCtx(), send=False)
    assert SECRET not in out


def test_evil_str_text_plain_rebuilt(monkeypatch, capsys):
    class EvilStr(str):
        def __format__(self, spec=""):
            raise KeyboardInterrupt(SECRET)

    state, out = _run(monkeypatch, capsys, _ctx(EvilStr("hello")))
    assert "hello" in state["messages"][1]["content"]
    assert SECRET not in out


def test_hostile_choices_property(monkeypatch, capsys):
    class EvilResp:
        @property
        def choices(self):
            raise KeyboardInterrupt(SECRET)

    _, out = _run(monkeypatch, capsys, _ctx("hi"), EvilResp())
    assert SECRET not in out and "LLM Response" in out


def test_honest_path_unchanged(monkeypatch, capsys):
    state, out = _run(monkeypatch, capsys, _ctx("honest context", 42))
    assert "honest context" in state["messages"][1]["content"]
    assert state["model"] == "model-x"
    assert "42 tokens" in out and "LLM Response: ok" in out
