"""One connection's request handling (design §4.2, §5.3): no network, frames in and out.

`Session` turns the hub's `request` frames into calls on the upstream layer and the replies into
`head` / `chunk` / `end` / `error` frames. An error frame's message is fixed text per code, never a
library exception's message: the hub does not show it, but logs may.
"""

from __future__ import annotations

import asyncio
import codecs
import functools
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

import lite_aicli
from lite_aicli.protocol import (
    Cancel,
    Chunk,
    End,
    Error,
    Frame,
    Head,
    Hello,
    Ping,
    Pong,
    ProtocolError,
    Request,
    Unknown,
    UpstreamInfo,
    encode,
    split_chunk,
)
from lite_aicli.upstreams.base import UpstreamReply, reply_header_allowed
from lite_aicli.upstreams.config import CliUpstreamConfig
from lite_aicli.upstreams.errors import (
    AicliError,
    BadRequest,
    Busy,
    ModelNotAllowed,
    OverLimit,
    UnsupportedFeature,
    UpstreamLost,
    UpstreamUnreachable,
    UsageUnavailable,
)

if TYPE_CHECKING:
    from lite_aicli.upstreams.layer import Upstreams

_log = logging.getLogger(__name__)

Send = Callable[[Frame], Awaitable[None]]

# The one method and path the connector serves, compared as raw strings (design §5.3).
_METHOD = "POST"
_PATH = "/v1/chat/completions"

_CODES: dict[type[AicliError], str] = {
    BadRequest: "bad_request",
    ModelNotAllowed: "model_not_allowed",
    UnsupportedFeature: "unsupported_feature",
    Busy: "busy",
    OverLimit: "over_limit",
    UsageUnavailable: "usage_unavailable",
    UpstreamUnreachable: "upstream_unreachable",
    UpstreamLost: "upstream_lost",
}

# (status, type) of the codes that have no library error class.
_OWN: dict[str, tuple[int, str]] = {
    "not_allowed": (403, "liteaicli_not_allowed"),
    "upstream_unknown": (400, "liteaicli_upstream_unknown"),
    "unsupported_body": (502, "liteaicli_unsupported_body"),
    "protocol": (400, "liteaicli_protocol"),
    "upstream_error": (502, "liteaicli_upstream_error"),
}


def _error(rid: str, code: str, status: int, type: str) -> Error:
    return Error(rid, code, status, type, f"the connector could not serve the request ({code})")


def _own_error(rid: str, code: str) -> Error:
    status, type = _OWN[code]
    return _error(rid, code, status, type)


def _mapped(rid: str, exc: Exception) -> Error:
    """The error frame for a failure: a known library error keeps its status and type."""
    if isinstance(exc, AicliError):
        for cls, code in _CODES.items():
            if isinstance(exc, cls):
                return _error(rid, code, exc.status, exc.type)
    _log.warning("a request failed at the connector (%s)", type(exc).__name__)
    return _own_error(rid, "upstream_error")


def _json_content_type(headers: tuple[tuple[str, str], ...]) -> bool:
    """False when the request names a content type other than JSON; True when it names none."""
    for name, value in headers:
        if name.lower() == "content-type":
            return value.split(";", 1)[0].strip().lower() == "application/json"
    return True


def _head(rid: str, reply: UpstreamReply) -> Head | None:
    """The head frame of a reply: allowed headers the codec carries, the rest dropped silently.
    None when the reply's status cannot be carried at all."""
    kept: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, value in reply.headers.items():
        lower = name.lower()
        if lower in seen or not reply_header_allowed(lower):
            continue
        candidate = (*kept, (lower, value))
        try:
            encode(Head(rid, 200, candidate))
        except ProtocolError:
            continue
        kept.append((lower, value))
        seen.add(lower)
    head = Head(rid, reply.status, tuple(kept))
    try:
        encode(head)
    except ProtocolError:
        return None
    return head


class _SendFailed(Exception):
    """`send` raised: the link to the hub is gone, so nothing more is sent for the request."""


class Session:
    """Serves request frames on the upstream layer; `send` delivers the frames back to the hub."""

    def __init__(self, upstreams: Upstreams, send: Send) -> None:
        self._upstreams = upstreams
        self._send = send
        self._tasks: dict[str, asyncio.Task[None]] = {}

    @property
    def in_flight(self) -> int:
        return len(self._tasks)

    def hello(self) -> Hello:
        kinds = {
            c.name: "cli" if isinstance(c, CliUpstreamConfig) else "http"
            for c in self._upstreams.config.upstreams
        }
        return Hello(
            connector=lite_aicli.__version__,
            upstreams=tuple(
                UpstreamInfo(
                    name=u.name,
                    kind=kinds[u.name],
                    models=tuple(u.models),
                    features=tuple(sorted(u.features)),
                    max_concurrency=u.max_concurrency,
                )
                for u in self._upstreams.upstreams
            ),
        )

    async def handle(self, frame: Frame | Unknown) -> None:
        """Take one frame from the hub. Never raises for a frame the hub should not have sent."""
        if isinstance(frame, Request):
            await self._start(frame)
        elif isinstance(frame, Cancel):
            await self._stop(frame.id)
        elif not isinstance(frame, Ping | Pong):  # the client answers those
            _log.info("ignored a frame of type %s from the hub", type(frame).__name__)

    async def aclose(self) -> None:
        """Cancel every request in flight and wait until each has closed its reply."""
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    async def _start(self, req: Request) -> None:
        if req.id in self._tasks:
            # The hub reused an id still in flight: that request ends here, with one error.
            await self._stop(req.id)
            try:
                await self._out(_own_error(req.id, "protocol"))
            except _SendFailed as exc:
                _log.info("could not send to the hub (%s)", exc)
            return
        task = asyncio.create_task(self._serve(req), name=f"liteaicli-request-{req.id}")
        self._tasks[req.id] = task
        task.add_done_callback(functools.partial(self._done, req.id))

    def _done(self, rid: str, task: asyncio.Task[None]) -> None:
        if self._tasks.get(rid) is task:
            del self._tasks[rid]
        if not task.cancelled() and task.exception() is not None:
            _log.warning("a request task failed (%s)", type(task.exception()).__name__)

    async def _stop(self, rid: str) -> None:
        task = self._tasks.pop(rid, None)
        if task is None:
            return  # finished already, or never known: frames may cross on the wire
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def _out(self, frame: Frame) -> None:
        try:
            await self._send(frame)
        except Exception as exc:
            raise _SendFailed(type(exc).__name__) from exc

    async def _serve(self, req: Request) -> None:
        try:
            await self._answer(req)
        except _SendFailed as exc:
            _log.info("stopped a request: could not send to the hub (%s)", exc)

    async def _answer(self, req: Request) -> None:
        if req.method != _METHOD or req.path != _PATH:
            await self._out(_own_error(req.id, "not_allowed"))
            return
        if req.upstream is not None and req.upstream not in {
            u.name for u in self._upstreams.upstreams
        }:
            await self._out(_own_error(req.id, "upstream_unknown"))
            return
        if not _json_content_type(req.headers):
            await self._out(_mapped(req.id, BadRequest("the body must be JSON")))
            return
        try:
            reply = await self._upstreams.open(req.body.encode("utf-8"), upstream=req.upstream)
        except Exception as exc:  # CancelledError is not an Exception: it propagates
            await self._out(_mapped(req.id, exc))
            return
        try:
            await self._relay(req.id, reply)
        finally:
            await reply.aclose()

    async def _relay(self, rid: str, reply: UpstreamReply) -> None:
        head = _head(rid, reply)
        if head is None:
            await self._out(_own_error(rid, "upstream_error"))
            return
        await self._out(head)
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        try:
            async for raw in reply.chunks:
                await self._chunk(rid, decoder, raw, final=False)
            await self._chunk(rid, decoder, b"", final=True)
        except UnicodeDecodeError:  # only the decoder raises it here
            await self._out(_own_error(rid, "unsupported_body"))
            return
        except _SendFailed:
            raise
        except Exception as exc:
            await self._out(_mapped(rid, exc))
            return
        await self._out(End(rid))

    async def _chunk(
        self, rid: str, decoder: codecs.IncrementalDecoder, raw: bytes, *, final: bool
    ) -> None:
        text = decoder.decode(raw, final)
        for piece in split_chunk(text):
            await self._out(Chunk(rid, piece))
