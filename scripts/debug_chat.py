#!/usr/bin/env python3
"""Debug what context a chat query retrieves.

Memory context is private: by default this prints only sizes. Showing the
context (--show-context) and sending it to the external LLM
(--send-to-llm) are explicit operator choices, never the default.
"""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _diagnostics import inert, owner_id, safe_attr  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.memory_ops import MemoryOps  # noqa: E402
from core.text_utils import safe_type_name, safe_stderr_print

# build_context_for_query is asked for 2,000 tokens, but its result is
# not trusted to honour that: whatever text comes back is capped here
# before it is shown or -- worse -- sent to an external LLM whole.
MAX_CONTEXT_CHARS = 16_000


def _plain_capped(value, cap: int) -> tuple[str, bool]:
    """(plain str of at most cap chars, was_truncated); never raises.

    Base-class slice/len bypass a str subclass's forged __format__/
    __len__, and a non-str (bytes, object) attests as empty instead of
    being repr-interpolated into the external LLM message.
    """
    try:
        return str.__getitem__(value, slice(cap)), str.__len__(value) > cap
    except BaseException:  # noqa: BLE001 - dirty result = no context
        return "", False


async def debug_chat(query: str, *, show_context: bool, send_to_llm: bool) -> None:
    print("🔍 Debug chat processing...")
    graphiti = await get_graphiti_client().ensure_ready()
    memory = MemoryOps(graphiti, owner_id())

    query, _ = _plain_capped(query, 500)
    print(f"Getting context for: {inert(query)}")
    context_result = await memory.build_context_for_query(
        query, max_tokens=2000, include_episodes=True, include_entities=True)
    # safe_attr: a raising .text/.token_estimate property on a forged
    # result attests as absent, not as a secret-bearing escape; inert
    # renders the estimate without its __format__.
    text, truncated = _plain_capped(safe_attr(context_result, "text"),
                                    MAX_CONTEXT_CHARS)
    print(f"Context: {len(text)} chars{' (truncated)' if truncated else ''}, "
          f"{inert(safe_attr(context_result, 'token_estimate'))} tokens")
    if show_context:
        print(f"Context preview: {inert(text, max_len=2000)}")
    if not send_to_llm:
        print("LLM call skipped (pass --send-to-llm to send this context externally).")
        return

    from core.llm import _select_model_for_context, get_async_client

    llm_client = get_async_client()
    if llm_client is None:  # not truthiness: a forged __bool__ must not decide
        print("❌ No LLM client")
        return
    messages = [
        {"role": "system",
         "content": "You are a helpful AI assistant. Use the provided context "
                    "to answer questions. Answer in Russian."},
        {"role": "user",
         "content": f"Context from memory:\n{text}\n\nUser question: {query}\n\n"
                    "Please provide a helpful response based on the available context."},
    ]
    print("Sending context to LLM (explicit --send-to-llm)...")
    model, _ = _plain_capped(_select_model_for_context("chat"), 128)
    response = await llm_client.chat.completions.create(
        model=model, messages=messages, max_tokens=1000)
    # safe_attr + base-class indexing: a raising .choices/.message/
    # .content property or a forged sequence attests as no reply.
    choices = safe_attr(response, "choices")
    content = ""
    for base in (list, tuple):
        try:
            first = base.__getitem__(choices, 0)
        except BaseException:  # noqa: BLE001 - not that sequence / empty
            continue
        content = safe_attr(safe_attr(first, "message"), "content")
        if content is None:
            content = ""
        break
    print(f"LLM Response: {inert(content, max_len=4000)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("query", nargs="?", default="Лена",
                        help="query to retrieve context for (max 500 chars)")
    parser.add_argument("--show-context", action="store_true",
                        help="print a bounded inert preview of the memory context")
    parser.add_argument("--send-to-llm", action="store_true",
                        help="send the retrieved context to the configured LLM")
    args = parser.parse_args()
    query = args.query.strip()
    if not query or len(query) > 500:
        parser.error("query must be 1..500 characters")
    asyncio.run(debug_chat(query, show_context=args.show_context,
                           send_to_llm=args.send_to_llm))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # main.py mirror: genuine Ctrl-C and a forged interrupt with a
        # secret-bearing message both end here, message never printed.
        safe_stderr_print("Interrupted")
        raise SystemExit(130) from None
    except SystemExit as exc:
        # Numeric/None exit is intentional; a string/object code is
        # printed by the interpreter verbatim -- a forged
        # SystemExit(secret) must not leak through the guard.
        if exc.code is None or type(exc.code) is int:
            raise
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
    except BaseException as exc:  # noqa: BLE001 - no traceback: may embed credentials
        # Exception plus any custom BaseException subclass forged
        # driver/record code raises past an except-Exception guard.
        safe_stderr_print(f"Error: {safe_type_name(exc)}")
        raise SystemExit(1) from None
