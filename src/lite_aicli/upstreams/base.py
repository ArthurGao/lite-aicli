"""What every upstream looks like to the layer (standard library and `protocol` only)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

# The reply headers an entrance passes on (plus any "x-llmgw-*"): one allowlist for both
# entrances and the hub, kept in `protocol`.
from lite_aicli.protocol import IGNORED_HEADER, REPLY_HEADERS, reply_header_allowed

__all__ = [
    "CLOSE_GRACE_S",
    "IGNORED_HEADER",
    "REPLY_HEADERS",
    "ReportedUsage",
    "Upstream",
    "UpstreamReply",
    "close_within",
    "reply_header_allowed",
]

CLOSE_GRACE_S = 10.0  # how long closing a reply may take before it is abandoned


async def close_within(
    close: Callable[[], Coroutine[Any, Any, None]], grace_s: float, log: logging.Logger, what: str
) -> None:
    """Run `close()` as its own task and wait for it, at most `grace_s` seconds.

    A cancellation of the caller does not interrupt the close: it is re-raised once the close
    ended or was abandoned. A close still running after `grace_s` is cancelled and left with a
    warning, so no caller waits forever on a hung upstream. Failures are logged by type only.
    """
    loop = asyncio.get_running_loop()
    # Eager: a close that never suspends ends here, with no extra turn of the loop before the
    # caller goes on (the slot is freed as soon as it was before).
    task: asyncio.Task[None] = asyncio.Task(close(), loop=loop, eager_start=True)
    deadline = loop.time() + grace_s
    cancelled = False
    while not task.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            log.warning("closing %s took over %g s; it was abandoned", what, grace_s)
            task.cancel()
            task.add_done_callback(lambda t: t.cancelled() or t.exception())  # never "unretrieved"
            break
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError:
            cancelled = True
    if task.done() and not task.cancelled() and task.exception() is not None:
        log.warning("closing %s failed (%s)", what, type(task.exception()).__name__)
    if cancelled:
        raise asyncio.CancelledError


@dataclass(frozen=True)
class ReportedUsage:
    """An upstream's own count of a reply's tokens.

    `final` False: the run had not finished; `total_tokens` is what it used so far (None when
    nothing is known yet).
    """

    total_tokens: int | None
    final: bool


@dataclass
class UpstreamReply:
    """An upstream's answer: status and headers now, body chunks as they arrive.

    `chunks` raises `UpstreamLost` if the upstream breaks after the status. `aclose()` releases
    whatever backs the reply; it is idempotent and safe after the chunks ended or failed.
    One task consumes `chunks` and closes the reply; the two are not safe from several tasks.
    `usage`, when set, returns the upstream's own count (`ReportedUsage`, or None when it has
    none): the layer prefers it to what it reads in the body.
    """

    status: int
    headers: dict[str, str]
    chunks: AsyncIterator[bytes]
    _close: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)
    usage: Callable[[], ReportedUsage | None] | None = field(default=None, repr=False)

    async def aclose(self) -> None:
        close, self._close = self._close, None
        if close is not None:
            await close()


class Upstream(Protocol):
    name: str
    models: tuple[str, ...]
    features: frozenset[str]
    max_concurrency: int
    # True: a reported `usage.total_tokens` is the cost, even 0. False: a reported 0 means the
    # upstream does not count, and the layer's estimate is used instead.
    trust_reported_usage: bool

    async def open(self, body: bytes, parsed: Mapping[str, Any]) -> UpstreamReply: ...

    async def aclose(self) -> None: ...
