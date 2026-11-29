"""What every upstream looks like to the layer (standard library only)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

REPLY_HEADERS = frozenset({"content-type", "retry-after", "x-liteaicli-ignored-params"})
# plus any "x-llmgw-*"


def reply_header_allowed(name: str) -> bool:
    lowered = name.lower()
    return lowered in REPLY_HEADERS or lowered.startswith("x-llmgw-")


@dataclass
class UpstreamReply:
    """An upstream's answer: status and headers now, body chunks as they arrive.

    `chunks` raises `UpstreamLost` if the upstream breaks after the status. `aclose()` releases
    whatever backs the reply; it is idempotent and safe after the chunks ended or failed.
    One task consumes `chunks` and closes the reply; the two are not safe from several tasks.
    """

    status: int
    headers: dict[str, str]
    chunks: AsyncIterator[bytes]
    _close: Callable[[], Awaitable[None]] | None = field(default=None, repr=False)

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
