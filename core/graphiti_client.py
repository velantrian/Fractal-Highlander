import asyncio
import hashlib
import inspect
import logging
import math
import os
import unicodedata
import weakref

from dotenv import load_dotenv
from graphiti_core import Graphiti
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client import LLMConfig, OpenAIClient
from neo4j.exceptions import ClientError

from core.config import get_config
from core.model_policy import (
    DEFAULT_GRAPHITI_MODEL,
    DEFAULT_GRAPHITI_SMALL_MODEL,
    DEFAULT_OPENAI_REASONING_EFFORT,
)
from core.driver_bounds import bounded_await
from core.embeddings import get_embedding, get_embedding_batch
from core.migrations import apply_migrations
from core.text_utils import (
    MC_VIRAMA_GLYPHS,
    safe_type_name,
    IDENTIFIER_COLON_LOOKALIKES,
    IDENTIFIER_PATH_BRACKET_LOOKALIKES,
    MODEL_SEPARATOR_BOX_LOOKALIKES,
)

logger = logging.getLogger(__name__)
load_dotenv()


def _safe_log(level: str, *args, **kwargs) -> None:
    # Logging must never mask the outcome it merely reports: a hostile
    # or broken logger/handler raising KeyboardInterrupt/SystemExit/
    # custom BaseException (2026-12-17 probe, 4/5 arms escaped verbatim
    # with its message, the scheduled-close arm died as a task
    # exception) blocked obtaining the replacement client -- the exact
    # failure _close_client_best_effort exists to prevent. Same guard
    # as core.embeddings/core.memory_ops. The logger call itself is
    # sync with no await point, so no genuine cancellation is
    # swallowed here.
    try:
        getattr(logger, level)(*args, **kwargs)
    except BaseException:  # noqa: BLE001 - log never masks outcome
        pass


_MAX_EMBEDDING_DIMENSIONS = 65536
_BLANK_GLYPHS = frozenset(
    "\u034f\u115f\u1160\u17b4\u17b5\u2800\u303f\u3164\uffa0\ufffc"
    # Egyptian full/half blank (Lo) + musical null notehead (So) render
    # as nothing yet counted as a visible base: a blank alone attested
    # a configured endpoint/password, "bolt://host"+blank a twin one.
    "\U00013441\U00013442\U0001d159"
)
# Invisible format-Mn (same set as core/types): Mongolian FVS, Egyptian
# mirror/damaged modifiers, Khitan filler — category Mn, so the Cc/Cf/Me
# filters missed them and "secret"+modifier was a silent twin credential.
_FORMAT_MN = frozenset(
    "\u180b\u180c\u180d\u180f\U00013440\U00016fe4"
    + "".join(chr(cp) for cp in range(0x13447, 0x13456)))
_BENIGN_SCHEMA_CODE = "Neo.ClientError.Schema.EquivalentSchemaRuleAlreadyExists"
# Mc-category viramas / musical combining stems (same nine as
# core/text_utils): after a foreign base they render as nothing, so
# "bolt://host"+U+A9C0 minted an invisible twin database identity and
# "secret"+U+A9C0 a silently different credential.
_MC_VIRAMAS = MC_VIRAMA_GLYPHS  # central registry, core.text_utils


def _has_visible(text: str) -> bool:
    """A visible base character (letter/number/symbol/punctuation).

    Combining marks, variation selectors, format chars and blank glyphs
    alone render as nothing; emoji, Cyrillic and punctuation stay visible.
    """
    return any(
        ch not in _BLANK_GLYPHS
        and ch not in _FORMAT_MN
        and unicodedata.category(ch)[0] in "LNSP"
        and unicodedata.category(ch) not in ("Co", "Cn")
        for ch in text
    )


def _has_visible_base(text: str) -> bool:
    """Identity/credential base: letter/number/other-symbol only.

    Narrower than _has_visible (embedder prose, where "$"/"..." stay
    legal text): bare punctuation/currency/math ("$", "€", "...", "+")
    attested a configured endpoint/user/password that cannot exist.
    Blank glyphs and Mc viramas never count as the base.
    """
    return any(
        ch not in _BLANK_GLYPHS
        and ch not in _FORMAT_MN
        and ch not in _MC_VIRAMAS
        and unicodedata.category(ch) in ("Lu", "Ll", "Lt", "Lm", "Lo",
                                         "Nd", "Nl", "No", "So")
        for ch in text
    )


def _clean_identity_field(value, *, what: str, max_chars: int) -> str:
    """URI/user identity: no invisible twin may mint a parallel database.

    "bolt://host" + braille-blank renders as the same endpoint yet digests
    as a different client identity, and a newline inside the URI forges
    log lines. Exact plain str, bounded, NFKC-stable, no whitespace or
    invisible/format characters, and a visible base required.
    """
    if type(value) is not str or not value or len(value) > max_chars:
        raise ValueError(f"graphiti {what} must be a bounded plain string")
    if unicodedata.normalize("NFKC", value) != value or not _has_visible_base(value):
        raise ValueError(f"graphiti {what} must be visible and NFKC-stable")
    # Path/box/colon look-alikes render as the honest URI/user spelling
    # ("bolt<U+2236>//host", "neo4j<U+2500>x") yet digest as a parallel
    # database identity; ASCII ":", "/", "[]" (IPv6) stay legal.
    if any(
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or ch in IDENTIFIER_PATH_BRACKET_LOOKALIKES
        or ch in MODEL_SEPARATOR_BOX_LOOKALIKES
        or ch in IDENTIFIER_COLON_LOOKALIKES
        or ch.isspace()
        or unicodedata.category(ch)
        in ("Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp", "Me")
        for ch in value
    ):
        raise ValueError(f"graphiti {what} contains invisible characters")
    return value


def _clean_password(value) -> str:
    """A credential must be visibly present, not blank glyphs alone.

    Internal spaces and unicode prose stay legitimate; blank/private-use/
    noncharacter/format characters do not, because an invisible-only
    password attested a configured database that cannot authenticate.
    """
    if type(value) is not str or not value or len(value) > 4096:
        raise ValueError("graphiti password must be a bounded plain string")
    if not _has_visible_base(value) or any(
        ch in _BLANK_GLYPHS
        or ch in _FORMAT_MN
        or ch in _MC_VIRAMAS
        or unicodedata.category(ch)
        in ("Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp", "Me")
        for ch in value
    ):
        raise ValueError("graphiti password contains invisible characters")
    return value


def _clean_vector(vector) -> list[float]:
    """A provider glitch must not put strings/bools/NaN into the index.

    Exact plain types only: a list/float subclass can lie in __iter__ /
    __len__ / __float__ and invent a vector that was never stored, and a
    huge int must fail as a provider glitch, not an OverflowError crash.
    """
    if type(vector) not in (list, tuple) or not 0 < len(vector) <= _MAX_EMBEDDING_DIMENSIONS:
        raise RuntimeError("embedding vector has an invalid shape")
    cleaned = []
    for value in vector:
        if type(value) not in (int, float):
            raise RuntimeError("embedding vector has a non-finite or non-numeric value")
        try:
            number = float(value)
        except OverflowError:
            raise RuntimeError(
                "embedding vector has a non-finite or non-numeric value"
            ) from None
        if not math.isfinite(number):
            raise RuntimeError("embedding vector has a non-finite or non-numeric value")
        cleaned.append(number)
    if not any(cleaned):
        # An all-zero vector is indexable but semantically meaningless
        # (cosine undefined): a provider glitch must not attest it as a
        # real embedding at the Graphiti index boundary either.
        raise RuntimeError("embedding vector must not be the zero vector")
    return cleaned


class CustomEmbedder(EmbedderClient):
    """Graphiti embedder backed by the project cache.

    Embedding failures are fail-closed: a zero vector is never fabricated because
    it would create valid-looking but semantically meaningless vector entries.
    """

    async def create(self, input_data):
        # Exact plain types: a str/list subclass lying in __len__/__iter__
        # bypasses the downstream text/batch caps and invents input.
        if type(input_data) is str:
            if not _has_visible(input_data):
                # Invisible-only text survives downstream normalisation
                # (braille blank is not stripped) and would pay the
                # provider for a vector attesting phantom content.
                raise ValueError("embedding input must contain visible text")
            result = await get_embedding(input_data)
            if result is None:
                raise RuntimeError("embedding service unavailable for string input")
            return _clean_vector(result)

        if type(input_data) is list:
            if not input_data:
                raise ValueError("embedding input list is empty")
            if len(input_data) > 10_000 or not all(
                type(item) is str for item in input_data
            ):
                raise TypeError("embedding input list must contain only strings")
            # Graphiti's single-vector method returns the first embedding
            # even for list input (provider contract); it does not average
            # the texts into a vector none of them had. Embed only that
            # first text: embedding the rest paid provider latency/cost for
            # vectors that were discarded, and a failure in a discarded
            # text failed the one vector actually requested. Call
            # create_batch for all vectors.
            return await self.create(input_data[0])

        raise TypeError(f"unsupported embedding input type: {safe_type_name(input_data)}")

    async def create_batch(self, input_data_list):
        # A bare string is one text, not a batch of characters; anything
        # but a list/tuple of strings is rejected before the provider call.
        if type(input_data_list) not in (list, tuple) or len(
            input_data_list
        ) > 10_000 or not all(type(item) is str for item in input_data_list):
            raise TypeError("embedding batch must be a sequence of strings")
        if not input_data_list:
            return []
        if not all(_has_visible(item) for item in input_data_list):
            raise ValueError("embedding batch must contain visible text")
        vectors = await get_embedding_batch(list(input_data_list))
        if type(vectors) not in (list, tuple):
            raise RuntimeError("incomplete embedding batch")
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
        uri = _clean_identity_field(uri, what="uri", max_chars=2048)
        user = _clean_identity_field(user, what="user", max_chars=512)
        password = _clean_password(password)
        # Fresh env, not the lru-cached config (same lesson as
        # core.llm/core.embeddings, 2026-12-16 probe): a rotated
        # OPENAI_API_KEY or changed GRAPHITI_OPENAI_* model left the
        # singleton attesting the old credential/model forever, because
        # the identity digest covered only the database fields.
        llm_fields = _llm_identity_fields()
        api_key, base_url, _org, _project, model, small_model, effort = (
            llm_fields)
        llm_client = OpenAIClient(
            config=LLMConfig(
                api_key=api_key or None,
                base_url=base_url or None,
                model=model,
                small_model=small_model,
            ),
            reasoning=effort,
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
        # Identity of the database AND the LLM credential/endpoint/models
        # this client points at, as a digest so a changed NEO4J_*/OPENAI_*/
        # GRAPHITI_* env is detected without keeping a second plaintext
        # copy of either secret or echoing it in errors. Org/project are
        # read by the SDK from env at construction (LLMConfig has no
        # fields for them), so they belong in the digest: a change refuses
        # until force_new rebuilds under the new scope.
        self._identity_digest = _identity_digest(uri, user, password,
                                                 *llm_fields)

    async def _initialize(self) -> Graphiti:
        try:
            await self._graphiti.build_indices_and_constraints()
        except ClientError as exc:
            # Only the driver's own error code attests the benign race; a
            # message merely containing the name (echoed input, a different
            # failure quoting it) must not swallow a real schema error.
            code = getattr(exc, "code", None)
            # Exact code only: a forged "EvilEquivalentSchemaRuleAlreadyExists"
            # suffix must not swallow a real schema failure.
            if type(code) is not str or code != _BENIGN_SCHEMA_CODE:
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
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 3600
        ):
            raise ValueError("timeout_seconds must be a finite number in (0, 3600]")
        if self._ready is True:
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
            # bounded_await over shield(task), not wait_for(shield)
            # (2026-12-16 probe): the shield is intentional -- init
            # is single-flight shared, so one caller's timeout/cancel
            # must not cancel it for the others, and a timed-out
            # caller attests nothing while init continues. But an
            # init raising TimeoutError was re-attested as "did not
            # finish within Xs; continues in the background" when it
            # had actually failed, and a self-cancelling init escaped
            # as outer cancellation. bounded_await cancels only its
            # own wrapper (shield keeps init alive) and converts
            # driver TimeoutError/self-cancel to RuntimeError; only
            # a real budget expiry reaches the TimeoutError below.
            return await bounded_await(
                asyncio.shield(task), timeout_seconds)
        except TimeoutError:
            raise TimeoutError(
                "Graphiti initialization did not finish within "
                f"{timeout_seconds:g}s; it continues in the background and "
                "the next call joins the same attempt"
            ) from None

    def _forget_failed_init(self, task: asyncio.Task) -> None:
        if task.cancelled() or task.exception() is not None:
            if self._ready_task is task:
                self._ready_task = None

    async def close(self, timeout_seconds: float = 10.0) -> None:
        """Close the underlying driver; a later ensure_ready re-initializes.

        Bounded like ensure_ready: a hung driver close (or an init task
        ignoring cancellation) must not block shutdown forever, and a
        sync close returning a non-awaitable fails inertly, not as a raw
        await TypeError leaking the returned value.
        """
        if (
            type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 3600
        ):
            raise ValueError("timeout_seconds must be a finite number in (0, 3600]")

        async def _close() -> None:
            task, self._ready_task = self._ready_task, None
            if task is not None and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            self._ready = False
            close = getattr(self._graphiti, "close", None)
            if close is not None:
                closing = close()
                if not inspect.isawaitable(closing):
                    raise TypeError("graphiti close must return an awaitable")
                await closing

        try:
            # bounded_await, not wait_for (2026-12-16 probe): a
            # driver close swallowing CancelledError attested a
            # clean close ~5x past the budget, a driver TimeoutError
            # masqueraded as budget expiry, and a self-cancel as
            # outer cancellation. Only a real expiry is TimeoutError
            # below; the abandoned close is never attested.
            await bounded_await(_close(), timeout_seconds)
        except TimeoutError:
            self._ready = False
            raise TimeoutError(
                "Graphiti close did not finish within "
                f"{timeout_seconds:g}s"
            ) from None

    @property
    def raw(self) -> Graphiti:
        return self._graphiti


def _llm_identity_fields() -> tuple[str, str, str, str, str, str, str]:
    """Current OPENAI_*/GRAPHITI_* identity, read fresh from env.

    Values are the ones actually handed to the SDK (padding stripped,
    defaults applied, effort normalised), so the digest attests the
    constructed client, never a stale config snapshot. A set-but-blank
    or invisible-twin field is refused fail-closed without echoing it:
    bypassing the cached config must not bypass its validation either.
    Empty key/base_url/org/project stay empty (SDK default / no key),
    matching the previous config behaviour.
    """
    def _field(name: str, default: str, *, required: bool,
               max_chars: int) -> str:
        raw = os.getenv(name)
        if raw is None:
            return default
        value = raw.strip()
        if not value:
            if required:
                raise ValueError(f"{name} must not be empty")
            return ""
        return _clean_identity_field(value, what=name.lower(),
                                     max_chars=max_chars)

    effort = _field("GRAPHITI_OPENAI_REASONING_EFFORT",
                    DEFAULT_OPENAI_REASONING_EFFORT,
                    required=True, max_chars=16).lower()
    if effort not in ("none", "low", "medium", "high"):
        raise ValueError(
            "GRAPHITI_OPENAI_REASONING_EFFORT must be none/low/medium/high")
    return (
        _field("OPENAI_API_KEY", "", required=False, max_chars=4096),
        _field("OPENAI_BASE_URL", "", required=False, max_chars=2048),
        _field("OPENAI_ORG_ID", "", required=False, max_chars=512),
        _field("OPENAI_PROJECT_ID", "", required=False, max_chars=512),
        _field("GRAPHITI_OPENAI_MODEL", DEFAULT_GRAPHITI_MODEL,
               required=True, max_chars=256),
        _field("GRAPHITI_OPENAI_SMALL_MODEL", DEFAULT_GRAPHITI_SMALL_MODEL,
               required=True, max_chars=256),
        effort,
    )


def _identity_digest(*fields: str) -> str:
    # Length-prefixed fields: a bare separator join collides across field
    # boundaries ("a\\0b"/"c" vs "a"/"b\\0c"), attesting a different
    # database as the same client identity.
    digest = hashlib.sha256()
    for field in fields:
        if type(field) is not str:
            raise TypeError("graphiti identity fields must be plain strings")
        encoded = field.encode("utf-8", "surrogatepass")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


_graphiti_singleton: GraphitiClient | None = None
# Keyed by the loop object itself (weakly), not id(loop): a closed loop's id
# can be reused by a new loop, which would inherit a semaphore whose waiters
# belonged to the dead loop, and the old dict also grew one entry per loop
# for the life of the process.
_write_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = (
    weakref.WeakKeyDictionary()
)
_pending_closes: set[asyncio.Task] = set()
_BEST_EFFORT_CLOSE_TIMEOUT_SECONDS = 10.0


def _close_client_best_effort(client) -> None:
    """Close a replaced client's driver instead of leaking its pool.

    reset/force_new are synchronous, so with a running loop the close is
    scheduled (kept referenced until done, failures logged by type only);
    without one it runs bounded on a temporary loop. A close failure never
    blocks obtaining the replacement client.
    """
    # Sync surface first, separately from any await: a hostile close
    # property or sync close() raising KeyboardInterrupt/SystemExit/a
    # custom BaseException (message may carry the bolt secret) escaped
    # the old ``except Exception`` arms verbatim and blocked the
    # replacement (2026-12-17 probe, 16 holes). There is no await point
    # during sync evaluation, so such a raise is never genuine outer
    # cancellation.
    try:
        close = getattr(client, "close", None)
    except BaseException as exc:  # noqa: BLE001 - best effort, see docstring
        _safe_log("warning", 
            "Closing replaced Graphiti client failed: %s", safe_type_name(exc)
        )
        return
    if close is None:
        return
    try:
        closing = close()
    except BaseException as exc:  # noqa: BLE001 - best effort
        _safe_log("warning", 
            "Closing replaced Graphiti client failed: %s", safe_type_name(exc)
        )
        return
    try:
        is_coroutine = inspect.iscoroutine(closing)
    except BaseException:  # noqa: BLE001 - hostile __class__ surface
        is_coroutine = False
    if not is_coroutine:
        _safe_log("warning", 
            "Closing replaced Graphiti client failed: TypeError"
        )
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None:
        async def _scheduled_close() -> None:
            # Bounded like the no-loop arm (a hanging close previously
            # leaked its task forever), and BaseException-contained:
            # a bare task raising KeyboardInterrupt/SystemExit is
            # re-raised by asyncio into the caller's loop, crashing
            # unrelated work (2026-12-17 probe). bounded_await already
            # converts the close's own BaseExceptions, so a
            # CancelledError here is genuine outer cancellation.
            try:
                await bounded_await(
                    closing, _BEST_EFFORT_CLOSE_TIMEOUT_SECONDS)
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # noqa: BLE001 - best effort
                _safe_log("warning", 
                    "Closing replaced Graphiti client failed: %s",
                    safe_type_name(exc),
                )

        try:
            task = loop.create_task(_scheduled_close())
        except BaseException as exc:  # noqa: BLE001 - best effort
            closing.close()
            _safe_log("warning", 
                "Closing replaced Graphiti client failed: %s",
                safe_type_name(exc),
            )
            return
        _pending_closes.add(task)
        task.add_done_callback(_pending_closes.discard)
        return
    try:
        # bounded_await, not wait_for: a close swallowing
        # CancelledError hung asyncio.run past every bound.
        asyncio.run(bounded_await(
            closing, _BEST_EFFORT_CLOSE_TIMEOUT_SECONDS))
    except Exception as exc:  # noqa: BLE001 - best effort; bounded_await
        # already converts the close's own BaseExceptions, so a
        # KeyboardInterrupt here is the user's and must propagate.
        _safe_log("warning", 
            "Closing replaced Graphiti client failed: %s", safe_type_name(exc)
        )


def reset_graphiti_client() -> None:
    global _graphiti_singleton
    old, _graphiti_singleton = _graphiti_singleton, None
    _write_semaphores.clear()
    if old is not None:
        _close_client_best_effort(old)


def get_graphiti_client(*, force_new: bool = False) -> GraphitiClient:
    global _graphiti_singleton

    if type(force_new) is not bool:
        raise TypeError("force_new must be a bool")
    uri = (os.getenv("NEO4J_URI") or "").strip()
    user = (os.getenv("NEO4J_USER") or "").strip()
    password = os.getenv("NEO4J_PASSWORD") or ""
    if not uri or not user or not password.strip():
        raise RuntimeError("ENV vars NEO4J_URI/USER/PASSWORD are required")

    if _graphiti_singleton is not None and not force_new:
        # A changed NEO4J_* env must not silently keep reading/writing the
        # previous database, and a rotated OPENAI_*/GRAPHITI_* identity
        # must not silently keep sending memory to the previous
        # credential/endpoint/model: both are scope leaks, not cache
        # hits. The caller decides explicitly via force_new/reset.
        if _graphiti_singleton._identity_digest != _identity_digest(
            uri, user, password, *_llm_identity_fields()
        ):
            raise RuntimeError(
                "NEO4J_*/OPENAI_*/GRAPHITI_* identity changed since the "
                "Graphiti client was created; call "
                "get_graphiti_client(force_new=True) or "
                "reset_graphiti_client() to switch explicitly"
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
        configured = get_config().app.write_semaphore_limit
        # A forged config value must not remove write serialisation
        # (huge/str/float limit) or crash the first write.
        limit = configured if type(configured) is int and 1 <= configured <= 64 else 1
        semaphore = asyncio.Semaphore(limit)
        _write_semaphores[loop] = semaphore
    return semaphore
