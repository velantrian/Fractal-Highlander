"""
Bootstrap utilities for initializing Graphiti and application state.
"""

import inspect

from core.graphiti_client import get_graphiti_client


async def ensure_graphiti_ready():
    """
    Ensure Graphiti client is ready and initialized.
    
    Returns:
        Graphiti instance ready for use
    """
    # Fail closed: a missing/non-callable ensure_ready, a synchronous
    # (non-awaitable) result, or a falsy ready value (None/False/0/""/[])
    # is not readiness. Returning it as if ready would let callers proceed
    # against an uninitialized client or silently skip memory.
    client = get_graphiti_client()
    ensure_ready = getattr(client, "ensure_ready", None) if client is not None else None
    if not callable(ensure_ready):
        raise RuntimeError("Graphiti client unavailable")
    pending = ensure_ready()
    if not inspect.isawaitable(pending):
        raise RuntimeError("Graphiti client did not become ready")
    ready = await pending
    if not ready:
        raise RuntimeError("Graphiti client did not become ready")
    return ready

