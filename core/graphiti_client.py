import asyncio
import hashlib
import logging
import math
import os
import weakref

from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client import LLMConfig, OpenAIClient
from neo4j.exceptions import ClientError

from core.config import get_config
from core.embeddings import get_embedding, get_embedding_batch
from core.migrations import apply_migrations

logger = logging.getLogger(__name__)
load_dotenv()


_MAX_EMBEDDING_DIMENSIONS = 65536


def _clean_vector(vector) -> list[float]:
    """A provider glitch must not put strings/bools/NaN into the index."""
    if not isinstance(vector, (list, tuple)) or not 0 < len(vector) <= _MAX_EMBEDDING_DIMENSIONS:
        raise RuntimeError("embedding vector has an invalid shape")
    cleaned = []
    for value in vector:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError("embedding vector has a non-finite or non-numeric value")
        cleaned.append(float(value))
    return cleaned


class CustomEmbedder(EmbedderClient):
    """Graphiti embedder backed by the project cache.

    Embedding failures are fail-closed: a zero vector is never fabricated because
    it would create valid-looking but semantically meaningless vector entries.
    """

    async def create(self, input_data):
        if isinstance(input_data, str):
            result = await get_embedding(input_data)
            if result is None:
                raise RuntimeError("embedding service unavailable for string input")
            return _clean_vector(result)

        if isinstance(input_data, list):
            if not input_data:
                raise ValueError("embedding input list is empty")
            if not all(isinstance(item, str) for item in input_data):
                raise TypeError("embedding input list must contain only strings")
            # Graphiti's single-vector method returns the first embedding
            # even for list input (provider contract); it does not average
            # the texts into a vector none of them had. Embed only that
            # first text: embedding the rest paid provider latency/cost for
            # vectors that were discarded, and a failure in a discarded
            # text failed the one vector actually requested. Call
            # create_batch for all vectors.
            return await self.create(input_data[0])

        raise TypeError(f"unsupported embedding input type: {type(input_data).__name__}")

    async def create_batch(self, input_data_list):
        # A bare string is one text, not a batch of characters; anything
        # but a list/tuple of strings is rejected before the provider call.
        if not isinstance(input_data_list, (list, tuple)) or not all(
            isinstance(item, str) for item in input_data_list
        ):
            raise TypeError("embedding batch must be a sequence of strings")
        if not input_data_list:
            return []
        vectors = await get_embedding_batch(list(input_data_list))
        # Fail-closed: a short/None-padded batch must not silently shift
        # vectors onto the wrong texts, and one provider glitch returning
        # mixed (or zero) dimensions must not reach the vector index
        # (Claude Duet, 2026-12-15).
        if len(vectors) != len(input_data_list) or any(vector is None for vector in vectors):
            raise RuntimeError("incomplete embedding batch")
        cleaned = [_clean_vector(vector) for vector in vectors]
        dimensions = {len(vector) for vector in cleaned}
        if len(dimensions) != 1:
            raise RuntimeError("embedding dimension mismatch")
        return cleaned


class GraphitiClient:
    """Lazy Graphiti wrapper with idempotent schema initialization."""

    def __init__(self, uri: str, user: str, password: str):
        config = get_config()
        llm_client = OpenAIClient(
            config=LLMConfig(
                api_key=config.llm.openai_api_key or None,
                model=config.llm.graphiti_openai_model,
                small_model=config.llm.graphiti_openai_small_model,
            ),
            reasoning=config.llm.graphiti_openai_reasoning_effort,
        )
        self._graphiti = Graphiti(
            uri=uri,
            user=user,
            password=password,
            llm_client=llm_client,
            embedder=CustomEmbedder(),
        )
        self._ready = False
        self._ready_task: asyncio.Task | None = None
        # Identity of the database this client points at, as a digest so a
        # changed NEO4J_* env is detected without keeping a second plaintext
        # copy of the password or echoing it in errors.
        self._identity_digest = _identity_digest(uri, user, password)

    async def _initialize(self) -> Graphiti:
        try:
            await self._graphiti.build_indices_and_constraints()
        except ClientError as exc:
            if "EquivalentSchemaRuleAlreadyExists" not in str(exc):
                raise
        await apply_migrations(self._graphiti)
        self._ready = True
        return self._graphiti

    async def ensure_ready(self, timeout_seconds: float = 300.0) -> Graphiti:
        """Return the initialized Graphiti, initializing once (single-flight).

        Initialization is shared: concurrent callers join the same task, and
        one caller's timeout or cancellation does not cancel initialization
        for the others (the previous lock had no bound at all, so a hung
        index build blocked every chat/upload/MCP call forever, fast route
        included). A failed initialization is not cached; the next call
        retries. The default bound is generous because building indices on
        a large graph is legitimately slow, but it is a bound.
        """
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 3600
        ):
            raise ValueError("timeout_seconds must be a finite number in (0, 3600]")
        if self._ready:
            return self._graphiti

        loop = asyncio.get_running_loop()
        task = self._ready_task
        if task is not None and task.done():
            # A finished task that did not set _ready failed or was
            # cancelled; its exception was delivered to its waiters (and
            # retrieved by the done callback), so retry cleanly.
            task = None
            self._ready_task = None
        if task is not None and task.get_loop() is not loop:
            if task.get_loop().is_closed():
                # The loop that owned initialization is gone; that task can
                # never complete, so a fresh attempt on this loop is the
                # only honest path.
                task = None
                self._ready_task = None
            else:
                raise RuntimeError(
                    "Graphiti initialization is running on another event loop"
                )
        if task is None:
            task = loop.create_task(self._initialize())
            self._ready_task = task
            task.add_done_callback(self._forget_failed_init)
        try:
            return await asyncio.wait_for(
                asyncio.shield(task), timeout=timeout_seconds
            )
        except asyncio.TimeoutError:
            raise TimeoutError(
                "Graphiti initialization did not finish within "
                f"{timeout_seconds:g}s; it continues in the background and "
                "the next call joins the same attempt"
            ) from None

    def _forget_failed_init(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is not None:
            if self._ready_task is task:
                self._ready_task = None

    async def close(self) -> None:
        """Close the underlying driver; a later ensure_ready re-initializes."""
        task, self._ready_task = self._ready_task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._ready = False
        close = getattr(self._graphiti, "close", None)
        if close is not None:
            await close()

    @property
    def raw(self) -> Graphiti:
        return self._graphiti


def _identity_digest(uri: str, user: str, password: str) -> str:
    return hashlib.sha256(
        "\0".join((uri, user, password)).encode("utf-8", "surrogatepass")
    ).hexdigest()


_graphiti_singleton: GraphitiClient | None = None
# Keyed by the loop object itself (weakly), not id(loop): a closed loop's id
# can be reused by a new loop, which would inherit a semaphore whose waiters
# belonged to the dead loop, and the old dict also grew one entry per loop
# for the life of the process.
_write_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)
_pending_closes: set[asyncio.Task] = set()


def _close_client_best_effort(client) -> None:
    """Close a replaced client's driver instead of leaking its pool.

    reset/force_new are synchronous, so with a running loop the close is
    scheduled (kept referenced until done, failures logged by type only);
    without one it runs bounded on a temporary loop. A close failure never
    blocks obtaining the replacement client.
    """
    close = getattr(client, "close", None)
    if close is None:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        task = loop.create_task(close())
        _pending_closes.add(task)

        def _done(done: asyncio.Task) -> None:
            _pending_closes.discard(done)
            if not done.cancelled() and done.exception() is not None:
                logger.warning(
                    "Closing replaced Graphiti client failed: %s",
                    type(done.exception()).__name__,
                )

        task.add_done_callback(_done)
        return
    try:
        asyncio.run(asyncio.wait_for(close(), timeout=10.0))
    except Exception as exc:  # noqa: BLE001 - best effort, see docstring
        logger.warning(
            "Closing replaced Graphiti client failed: %s", type(exc).__name__
        )


def reset_graphiti_client() -> None:
    global _graphiti_singleton
    old, _graphiti_singleton = _graphiti_singleton, None
    _write_semaphores.clear()
    if old is not None:
        _close_client_best_effort(old)


def get_graphiti_client(*, force_new: bool = False) -> GraphitiClient:
    global _graphiti_singleton

    if not isinstance(force_new, bool):
        raise TypeError("force_new must be a bool")
    uri = (os.getenv("NEO4J_URI") or "").strip()
    user = (os.getenv("NEO4J_USER") or "").strip()
    password = os.getenv("NEO4J_PASSWORD") or ""
    if not uri or not user or not password.strip():
        raise RuntimeError("ENV vars NEO4J_URI/USER/PASSWORD are required")

    if _graphiti_singleton is not None and not force_new:
        # A changed NEO4J_* env must not silently keep reading/writing the
        # previous database: that is a memory-scope leak, not a cache hit.
        # The caller decides explicitly via force_new/reset.
        if _graphiti_singleton._identity_digest != _identity_digest(
            uri, user, password
        ):
            raise RuntimeError(
                "NEO4J_URI/USER/PASSWORD changed since the Graphiti client "
                "was created; call get_graphiti_client(force_new=True) or "
                "reset_graphiti_client() to switch databases explicitly"
            )
        return _graphiti_singleton

    old = _graphiti_singleton
    _graphiti_singleton = GraphitiClient(uri=uri, user=user, password=password)
    if old is not None:
        _close_client_best_effort(old)
    return _graphiti_singleton


def get_write_semaphore() -> asyncio.Semaphore:
    """Return an event-loop-local write semaphore using configured concurrency."""
    loop = asyncio.get_running_loop()
    semaphore = _write_semaphores.get(loop)
    if semaphore is None:
        limit = max(1, get_config().app.write_semaphore_limit)
        semaphore = asyncio.Semaphore(limit)
        _write_semaphores[loop] = semaphore
    return semaphore
