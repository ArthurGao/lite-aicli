"""`Local` (design §5.1): chat completions as Python calls over the upstream layer.

No server and no socket of its own. Every reply the layer opens is closed here, in a `finally`,
whatever happens to the consumer (an early stop, a parse failure, a cancellation).
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Mapping
from pathlib import Path
from typing import Any

from lite_aicli.upstreams import layer
from lite_aicli.upstreams.base import IGNORED_HEADER, UpstreamReply
from lite_aicli.upstreams.config import load
from lite_aicli.upstreams.errors import AicliError, BadRequest, UpstreamLost
from lite_aicli.upstreams.layer import Upstreams
from lite_aicli.upstreams.notice import require_accepted
from lite_aicli.upstreams.sse import DATA, DONE, LineSplitter

_TYPE = re.compile(r"[a-z0-9_]{1,64}")
_DEFAULT_TYPE = "liteaicli_upstream_error"


class UpstreamError(AicliError):
    """An upstream answered with a status outside 2xx.

    `type` is the upstream's `error.type` when it is a plain token, else `liteaicli_upstream_error`.
    The message names the status only; the parsed upstream body (or None) is `upstream_body`
    (`body` stays AicliError's method that builds the OpenAI-shaped reply).
    """

    def __init__(self, status: int, body: dict[str, Any] | None) -> None:
        super().__init__(f"the upstream answered with status {status}")
        self.status = status
        self.type = _DEFAULT_TYPE
        self.upstream_body = body
        error = body.get("error") if body is not None else None
        kind = error.get("type") if isinstance(error, dict) else None
        if isinstance(kind, str) and _TYPE.fullmatch(kind):
            self.type = kind


def _encode(request: Mapping[str, Any]) -> bytes:
    if not isinstance(request, Mapping):
        raise BadRequest("the request must be a mapping")
    try:
        return json.dumps(request).encode()
    except (TypeError, ValueError, RecursionError):
        raise BadRequest("the request cannot be encoded as JSON") from None


async def _read(reply: UpstreamReply) -> bytes:
    return b"".join([chunk async for chunk in reply.chunks])


def _ok(status: int) -> bool:
    return 200 <= status < 300


def _json_object(raw: bytes) -> dict[str, Any] | None:
    try:
        parsed = json.loads(raw)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


class _Sse:
    """Parses the `data:` events of SSE lines (LF, CRLF or CR, across chunks)."""

    def __init__(self) -> None:
        self._lines = LineSplitter(limit=None)  # the layer already bounds the whole reply

    def feed(self, chunk: bytes, *, final: bool = False) -> list[dict[str, Any] | None]:
        """Parsed `data:` objects in order; None stands for `[DONE]`."""
        lines = self._lines.feed(chunk)
        if final:
            lines += self._lines.flush()
        events = [self._event(line) for line in lines]
        return [e for e in events if e is not _SKIP]

    @staticmethod
    def _event(line: bytes) -> Any:
        if not line.startswith(DATA):
            return _SKIP
        data = line[len(DATA) :]
        if data.startswith(b" "):
            data = data[1:]
        if not data.strip():
            return _SKIP
        if data.strip() == DONE:
            return None
        parsed = _json_object(data)
        if parsed is None:
            raise UpstreamLost("the upstream sent a stream event that is not a JSON object")
        return parsed


_SKIP: Any = object()


class Local:
    """Chat completions over the configured upstreams, in this process.

    `Local` owns the `Upstreams` it is given: `aclose()` closes that layer and the upstreams in it.
    `last_ignored` names the request parameters the upstream ignored in the last call (from its
    `x-liteaicli-ignored-params` header); every call resets it.
    """

    def __init__(self, upstreams: Upstreams) -> None:
        self._layer = upstreams
        self.last_ignored: tuple[str, ...] = ()

    async def _open(self, raw: bytes, upstream: str | None) -> UpstreamReply:
        reply = await self._layer.open(raw, upstream=upstream)
        named = reply.headers.get(IGNORED_HEADER, "")
        self.last_ignored = tuple(p.strip() for p in named.split(",") if p.strip())
        return reply

    @classmethod
    def from_config(cls, path: Path | None = None, **kwargs: Any) -> Local:
        """`Local` over the configuration file; refuses (`ConfigError`, key `notice`) until the
        risk notice is accepted in the state dir it will use (`liteaicli accept-risk`)."""
        config = load(path)
        state_dir = kwargs.get("state_dir")
        require_accepted(state_dir if state_dir is not None else layer.default_state_dir())
        return cls(Upstreams(config, **kwargs))

    async def chat_completions(
        self, request: Mapping[str, Any], *, upstream: str | None = None
    ) -> dict[str, Any]:
        self.last_ignored = ()
        raw = _encode(request)
        stream = request.get("stream")
        if stream is not None and stream is not False:
            raise BadRequest("`stream` must be absent or false here; use chat_completions_stream")
        reply = await self._open(raw, upstream)
        try:
            raw = await _read(reply)
        finally:
            await reply.aclose()
        parsed = _json_object(raw)
        if not _ok(reply.status):
            raise UpstreamError(reply.status, parsed)
        if parsed is None:
            raise UpstreamLost("the upstream reply is not a JSON object")
        return parsed

    async def chat_completions_stream(
        self, request: Mapping[str, Any], *, upstream: str | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Yield the reply's events. Consume it to the end, or close the generator.

        After an early `break` the upstream reply (and its concurrency slot) is released only when
        the generator is closed: call `await gen.aclose()` or wrap it in `contextlib.aclosing`.
        """
        self.last_ignored = ()
        if not isinstance(request, Mapping):
            raise BadRequest("the request must be a mapping")
        raw = _encode({**request, "stream": True})
        reply = await self._open(raw, upstream)
        try:
            if not _ok(reply.status):
                raise UpstreamError(reply.status, _json_object(await _read(reply)))
            sse = _Sse()
            async for chunk in reply.chunks:
                for event in sse.feed(chunk):
                    if event is None:
                        return
                    yield event
            for event in sse.feed(b"", final=True):
                if event is None:
                    return
                yield event
            raise UpstreamLost("the upstream stream ended without [DONE]")
        finally:
            await reply.aclose()

    def models(self) -> list[dict[str, Any]]:
        return self._layer.models()

    async def aclose(self) -> None:
        await self._layer.aclose()
