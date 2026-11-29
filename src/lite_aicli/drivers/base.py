"""The driver interface every official-CLI driver offers its caller (standard library only)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import Any, Protocol


class DriverError(Exception):
    """A failure the caller turns into an OpenAI-shaped error reply."""

    def __init__(self, status: int, type: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.type = type  # e.g. "invalid_request_error", "liteaicli_unsupported_feature"
        self.message = message

    def body(self) -> dict[str, Any]:
        return {"error": {"message": self.message, "type": self.type, "param": None, "code": None}}


@dataclass
class StreamUsage:
    """Kept current by `Driver.stream`: the run's total tokens so far, and whether it finished.

    While the run streams, `total_tokens` is what its partial events reported so far (None until
    the first one); once the run has finished it is the run's own total and `final` is True,
    whether or not the request asked for a usage chunk, before the final chunk.
    """

    total_tokens: int | None = None
    final: bool = False


class Driver(Protocol):
    name: str  # "claude"
    features: frozenset[str]  # subset of {"tools", "structured", "stream"}

    def ignored(self, request: Mapping[str, Any]) -> tuple[str, ...]: ...

    async def complete(self, request: Mapping[str, Any]) -> dict[str, Any]: ...

    def stream(
        self, request: Mapping[str, Any], *, usage: StreamUsage | None = None
    ) -> AsyncIterator[dict[str, Any]]: ...

    async def aclose(self) -> None: ...
