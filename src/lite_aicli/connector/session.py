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
import re
from collections.abc import Awaitable, Callable, Coroutine
from typing import TYPE_CHECKING, Any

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
from lite_aicli.upstreams.base import UpstreamReply, close_within, reply_header_allowed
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
CLOSE_GRACE_S = 10.0  # how long closing a reply may take before it is abandoned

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


# What the codec carries in a head (design §4.2); a header outside it is dropped, not refused.
_TOKEN = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]{1,64}")
_MAX_HEADERS = 64
_MAX_HEADER_VALUE = 4096
_MAX_HEADER_BYTES = 16 * 1024


def _value_ok(value: str) -> bool:
    return len(value) <= _MAX_HEADER_VALUE and not any(
        (ord(c) < 0x20 and c != "\t") or ord(c) == 0x7F or 0xD800 <= ord(c) <= 0xDFFF for c in value
    )


def _head(rid: str, reply: UpstreamReply) -> Head | None:
    """The head frame of a reply: allowed headers the codec carries, the rest dropped silently.
    None when the reply cannot be carried at all (its status)."""
    kept: list[tuple[str, str]] = []
    seen: set[str] = set()
    total = 0
    for name, value in reply.headers.items():
        lower = name.lower()
        if (
            lower in seen
            or not reply_header_allowed(lower)
            or _TOKEN.fullmatch(lower) is None
            or not _value_ok(value)
            or len(kept) == _MAX_HEADERS
            or total + len(lower) + len(value) > _MAX_HEADER_BYTES
        ):
            continue
        kept.append((lower, value))
        seen.add(lower)
        total += len(lower) + len(value)
    head = Head(rid, reply.status, tuple(kept))
    try:
        encode(head)
    except ProtocolError:
        return None
    return head


class _SendFailed(Exception):
    """`send` raised: the link to the hub is gone, so nothing more is sent for the request."""


class Session:
    """Serves request frames on the upstream layer; `send` delivers the frames back to the hub.

    At most `sum(max_concurrency) + 8` request tasks live at once (closing ones included); at
    that cap `handle` waits for one to end, so a stuck `send` stops the reader instead of
    piling up tasks.
    """

    def __init__(
        self, upstreams: Upstreams, send: Send, *, close_grace_s: float = CLOSE_GRACE_S
    ) -> None:
        self._upstreams = upstreams
        self._send = send
        self._grace = close_grace_s
        self._names = frozenset(u.name for u in upstreams.upstreams)
        self._cap = sum(u.max_concurrency for u in upstreams.upstreams) + 8
        self._by_id: dict[str, asyncio.Task[None]] = {}  # requests the hub may still cancel
        self._live: set[asyncio.Task[None]] = set()  # every task not yet done, closing ones too
        self._closed = False

    @property
    def in_flight(self) -> int:
        return len(self._live)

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
        """Take one frame from the hub. Never raises for a frame the hub should not have sent;
        waits while the task cap is reached."""
        if self._closed:
            _log.info("ignored a frame of type %s: the session is closed", type(frame).__name__)
        elif isinstance(frame, Request):
            await self._start(frame)
        elif isinstance(frame, Cancel):
            self._stop(frame.id)
        elif not isinstance(frame, Ping | Pong):  # the client answers those
            _log.info("ignored a frame of type %s from the hub", type(frame).__name__)

    async def aclose(self) -> None:
        """Stop taking frames, cancel every request and wait until each has closed its reply."""
        self._closed = True
        for task in self._by_id.values():
            task.cancel()
        self._by_id.clear()
        while self._live:
            await asyncio.gather(*self._live, return_exceptions=True)
            await asyncio.sleep(0)  # a done task leaves `_live` in its callback, run by the loop

    async def reject(self, rid: str) -> None:
        """A frame for request `rid` broke the protocol: that request ends here, with one
        `protocol` error (a request still in flight under that id is cancelled first). Waits
        while the task cap is reached, like a request."""
        if self._closed:
            _log.info("ignored a broken frame: the session is closed")
        elif await self._admitted("a broken frame"):
            self._end_with_protocol_error(rid)

    async def _admitted(self, what: str) -> bool:
        """Wait until a task may start; False when the session closed meanwhile."""
        while len(self._live) >= self._cap:
            await asyncio.wait(set(self._live), return_when=asyncio.FIRST_COMPLETED)
            if self._closed:
                _log.info("ignored %s: the session is closed", what)
                return False
        return True

    def _end_with_protocol_error(self, rid: str) -> None:
        self._stop(rid)
        self._spawn(rid, self._refuse(_own_error(rid, "protocol")))

    async def _start(self, req: Request) -> None:
        if not await self._admitted("a frame of type Request"):
            return
        rid = req.id
        if rid in self._by_id:
            # The hub reused an id still in flight: that request ends here, with one error.
            self._end_with_protocol_error(rid)
            return
        self._spawn(rid, self._serve(req))

    def _spawn(self, rid: str, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work, name=f"liteaicli-request-{rid}")
        self._by_id[rid] = task
        self._live.add(task)
        task.add_done_callback(functools.partial(self._done, rid))

    def _done(self, rid: str, task: asyncio.Task[None]) -> None:
        self._live.discard(task)
        if self._by_id.get(rid) is task:
            del self._by_id[rid]
        if not task.cancelled() and task.exception() is not None:
            _log.warning("a request task failed (%s)", type(task.exception()).__name__)

    def _stop(self, rid: str) -> None:
        """Cancel a request without waiting for it: its task closes the reply on its own."""
        task = self._by_id.pop(rid, None)
        if task is not None:  # None: finished already, or never known (frames may cross)
            task.cancel()

    async def _out(self, frame: Frame) -> None:
        try:
            await self._send(frame)
        except Exception as exc:
            raise _SendFailed(type(exc).__name__) from None

    async def _refuse(self, frame: Error | End) -> None:
        try:
            await self._out(frame)
        except _SendFailed as exc:
            _log.info("stopped a request: could not send to the hub (%s)", exc)

    async def _serve(self, req: Request) -> None:
        """Answer one request. The body and any exception are dropped before an error frame is
        sent, so a request stuck behind a slow `send` holds only its frame."""
        rid, upstream = req.id, req.upstream
        refusal: Error | None = None
        if req.method != _METHOD or req.path != _PATH:
            refusal = _own_error(rid, "not_allowed")
        elif upstream is not None and upstream not in self._names:
            refusal = _own_error(rid, "upstream_unknown")
        elif not _json_content_type(req.headers):
            refusal = _mapped(rid, BadRequest("the body must be JSON"))
        if refusal is not None:
            del req
            await self._refuse(refusal)
            return
        data = req.body.encode("utf-8")
        del req
        reply: UpstreamReply | None = None
        try:
            reply = await self._upstreams.open(data, upstream=upstream)
        except Exception as exc:  # CancelledError is not an Exception: it propagates
            refusal = _mapped(rid, exc)
        del data
        if reply is None:
            assert refusal is not None
            await self._refuse(refusal)
            return
        # The reply is closed (its slot freed) before the hub hears that the request ended.
        try:
            last = await self._relay(rid, reply)
        except _SendFailed as exc:
            _log.info("stopped a request: could not send to the hub (%s)", exc)
            return
        finally:
            await close_within(reply.aclose, self._grace, _log, "a reply")
        await self._refuse(last)

    async def _relay(self, rid: str, reply: UpstreamReply) -> Error | End:
        """Send the head and the chunks; return the frame that ends the request."""
        head = _head(rid, reply)
        if head is None:
            return _own_error(rid, "upstream_error")
        await self._out(head)
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        try:
            async for raw in reply.chunks:
                await self._chunk(rid, decoder, raw, final=False)
            await self._chunk(rid, decoder, b"", final=True)
        except UnicodeDecodeError:  # only the decoder raises it here
            return _own_error(rid, "unsupported_body")
        except _SendFailed:
            raise
        except Exception as exc:
            return _mapped(rid, exc)
        return End(rid)

    async def _chunk(
        self, rid: str, decoder: codecs.IncrementalDecoder, raw: bytes, *, final: bool
    ) -> None:
        text = decoder.decode(raw, final)
        for piece in split_chunk(text):
            await self._out(Chunk(rid, piece))
