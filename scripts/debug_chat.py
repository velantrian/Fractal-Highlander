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

from _diagnostics import inert, owner_id  # noqa: E402
from core.graphiti_client import get_graphiti_client  # noqa: E402
from core.memory_ops import MemoryOps  # noqa: E402
from core.text_utils import safe_type_name


async def debug_chat(query: str, *, show_context: bool, send_to_llm: bool) -> None:
    print("🔍 Debug chat processing...")
    graphiti = await get_graphiti_client().ensure_ready()
    memory = MemoryOps(graphiti, owner_id())

    print(f"Getting context for: {inert(query)}")
    context_result = await memory.build_context_for_query(
        query, max_tokens=2000, include_episodes=True, include_entities=True)
    text = context_result.text or ""
    print(f"Context: {len(text)} chars, {context_result.token_estimate} tokens")
    if show_context:
        print(f"Context preview: {inert(text, max_len=2000)}")
    if not send_to_llm:
        print("LLM call skipped (pass --send-to-llm to send this context externally).")
        return

    from core.llm import _select_model_for_context, get_async_client

    llm_client = get_async_client()
    if not llm_client:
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
    response = await llm_client.chat.completions.create(
        model=_select_model_for_context("chat"),
        messages=messages, max_tokens=1000)
    choices = getattr(response, "choices", None) or []
    content = ""
    if choices:
        content = getattr(getattr(choices[0], "message", None), "content", "") or ""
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
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 - no traceback: may embed credentials
        print(f"Error: {safe_type_name(exc)}", file=sys.stderr)
        raise SystemExit(1) from None
