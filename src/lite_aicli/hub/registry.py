"""Live connector connections, one per account (design §6.4), and the requests in flight on each
(design §4.2). Standard library and `protocol` only.

A `Connection` owns one socket. Its reader never stops reading: each request has a bounded buffer
(`QUEUE_BYTES` of chunk data), and a request whose reader falls that far behind is cancelled
alone (`slow_consumer`) while pings and the other requests go on. Every send carries a deadline of
3 x `ping_s`; a send past it closes the socket (1011), so a connector that stops reading cannot
stall the hub. Before each request it forwards and on every ping tick the connection asks
`still_valid` whether its pairing token still exists; when it is gone the socket is closed with
4401. Nothing here sees a token, and no log line carries a frame's text.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, Literal, Protocol

from lite_aicli.common import race, retrieve
from lite_aicli.protocol import (
    CLOSE_BAD_TOKEN,
    CLOSE_GOING_AWAY,
    CLOSE_INTERNAL,
    CLOSE_PROTOCOL,
    CLOSE_REPLACED,
    CLOSE_TOO_BIG,
    Cancel,
    Chunk,
    End,
    Error,
    Frame,
    FrameTooBig,
    Head,
    Hello,
    Ping,
    Pong,
    ProtocolError,
    Request,
    Unknown,
    Welcome,
    decode,
    encode,
)

_log = logging.getLogger(__name__)

QUEUE_BYTES = 4 * 1024 * 1024  # chunk data buffered per request before it is cut (design §4.2)
DEFAULT_PING_S = 20
CLOSE_TIMEOUT_S = 5.0  # real time: bounds sending the close frame itself

Failure = Literal["connector_offline", "connector_lost", "slow_consumer", "protocol", "cancelled"]
Reply = Head | Chunk | End | Error
Sleep = Callable[[float], Awaitable[None]]


class HubRequestError(Exception):
    """A request could not be sent, or its reply was cut: `code` says why (never peer text)."""

    def __init__(self, code: Failure) -> None:
        super().__init__(code)
        self.code: Failure = code


class Socket(Protocol):
    """The part of a server-side WebSocket a connection uses."""

    async def receive(self) -> str | bytes | None:
        """The next message; None once the peer is gone."""
        ...

    async def send(self, text: str) -> None: ...

    async def close(self, code: int, reason: str) -> None: ...


class _Gone(Exception):
    """The connection is closed: nothing more is sent on it."""


async def within[T](aw: Awaitable[T], seconds: float, sleep: Sleep) -> T:
    """`aw`'s result, or `TimeoutError` once `sleep(seconds)` returns first (injected clock)."""
    done = await race(aw, sleep(seconds))
    if done is None or done.cancelled():
        raise TimeoutError
    return done.result()


class RequestHandle:
    """One request in flight: its reply frames in order (`Head`, `Chunk`s, then `End` or
    `Error`), or `HubRequestError` once it was cut. Iterating stops after `End` or `Error`."""

    def __init__(self, request_id: str, connection: Connection) -> None:
        self.id = request_id
        self._connection = connection
        self._items: deque[tuple[Reply, int]] = deque()  # each with its chunk bytes (0 if none)
        self._bytes = 0
        self._state: Literal["sent", "streaming", "done"] = "sent"
        self._failure: Failure | None = None
        self._returned_last = False
        self._wake = asyncio.Event()
        self._cut = asyncio.Event()

    @property
    def buffered(self) -> int:
        """Chunk data waiting to be read, in bytes."""
        return self._bytes

    async def next(self) -> Reply:
        while True:
            if self._items:
                item, size = self._items.popleft()
                self._bytes -= size
                if isinstance(item, End | Error):
                    self._returned_last = True
                return item
            if self._failure is not None:
                raise HubRequestError(self._failure)
            if self._returned_last:
                raise StopAsyncIteration
            self._wake.clear()
            await self._wake.wait()

    def __aiter__(self) -> RequestHandle:
        return self

    async def __anext__(self) -> Reply:
        return await self.next()

    async def cut(self) -> Failure:
        """Wait until the request is cut (`HubRequestError`'s code); never returns for a reply
        that ends normally. A reader blocked on a slow host races this against its write."""
        await self._cut.wait()
        assert self._failure is not None
        return self._failure

    async def cancel(self) -> None:
        """Stop the request: a `Cancel` goes to the connector unless the reply already ended."""
        await self._connection.cancel(self.id)

    # -- called by the connection --

    def _offer(self, frame: Reply) -> Failure | None:
        """Take one frame from the reader; a problem that cuts the request is returned."""
        size = 0
        if isinstance(frame, Error):
            self._state = "done"
        elif isinstance(frame, Head):
            if self._state != "sent":
                return "protocol"
            self._state = "streaming"
        elif self._state != "streaming":  # a chunk or end before the head
            return "protocol"
        elif isinstance(frame, Chunk):
            size = len(frame.data.encode("utf-8"))  # counted once, kept with the frame
            if self._bytes + size > QUEUE_BYTES:
                return "slow_consumer"
            self._bytes += size
        else:
            self._state = "done"
        self._items.append((frame, size))
        self._wake.set()
        return None

    @property
    def _finished(self) -> bool:
        return self._state == "done"

    def _fail(self, code: Failure) -> None:
        if self._failure is None and not self._finished:
            self._failure = code
            self._state = "done"
            self._items.clear()  # a cut reply hands nothing more out
            self._bytes = 0
            self._wake.set()
            self._cut.set()


class Slot:
    """One request's place in an upstream's `max_concurrency` on a connection; released once,
    by `release()` or on leaving its `with` block."""

    def __init__(self, counts: dict[str, int], upstream: str) -> None:
        self._counts: dict[str, int] | None = counts
        self._upstream = upstream

    def release(self) -> None:
        counts, self._counts = self._counts, None
        if counts is not None:
            counts[self._upstream] -= 1

    def __enter__(self) -> Slot:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class Connection:
    """One connector's socket: requests out, replies routed by id, keepalive, token re-check."""

    def __init__(
        self,
        socket: Socket,
        *,
        account: str,
        hello: Hello,
        still_valid: Callable[[], Awaitable[bool]],
        ping_s: int = DEFAULT_PING_S,
        sleep: Sleep = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.account = account
        self.hello = hello
        self.ping_s = ping_s
        self.close_code: int | None = None
        self.dropped = 0  # frames for an id not in flight, dropped (design §4.2)
        self._socket = socket
        self._still_valid = still_valid
        self._sleep = sleep
        self._clock = clock
        self._last_rx = clock()
        self._ids = itertools.count(1)
        self._inflight: dict[str, RequestHandle] = {}
        self._reserved: dict[str, int] = {}  # admitted requests per upstream (max_concurrency)
        self._lock = asyncio.Lock()
        self._closed = asyncio.Event()
        self._closer: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._on_close: Callable[[Connection], None] = lambda conn: None

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    @property
    def in_flight(self) -> int:
        return len(self._inflight)

    # -- requests --

    def reserve(self, upstream: str, limit: int) -> Slot | None:
        """Take one of `upstream`'s `limit` places on this connection, held until the slot is
        released; None when all are taken."""
        if self._reserved.get(upstream, 0) >= limit:
            return None
        self._reserved[upstream] = self._reserved.get(upstream, 0) + 1
        return Slot(self._reserved, upstream)

    async def request(self, frame: Request) -> RequestHandle:
        """Send `frame` under an id this connection issues (the frame's own id is replaced, so an
        id is never reused); the handle yields the reply."""
        if not await self.still_valid():
            raise HubRequestError("connector_offline")
        rid = f"h{next(self._ids)}"
        handle = RequestHandle(rid, self)
        self._inflight[rid] = handle
        try:
            await self._send(replace(frame, id=rid))
        except _Gone:
            self._inflight.pop(rid, None)
            handle._fail("connector_lost")
            raise HubRequestError("connector_lost") from None
        except BaseException:
            self._inflight.pop(rid, None)
            handle._fail("cancelled")
            self._spawn(self._send_quietly(Cancel(rid)))
            raise
        return handle

    async def still_valid(self) -> bool:
        """Whether the connection is open and its pairing token still exists; a revoked token
        closes the socket with 4401 first."""
        if self.closed:
            return False
        if not await self._still_valid():
            await self.close(CLOSE_BAD_TOKEN, "the pairing token was revoked")
            return False
        return not self.closed

    async def cancel(self, request_id: str) -> None:
        handle = self._inflight.pop(request_id, None)
        if handle is None:
            return
        handle._fail("cancelled")
        await self._send_quietly(Cancel(request_id))

    # -- sending --

    async def send_welcome(self, hub_version: str) -> bool:
        """Send `welcome`; False when the connection closed instead."""
        try:
            await self._send(Welcome(self.account, hub_version, self.ping_s))
        except _Gone:
            return False
        return True

    async def _send(self, frame: Frame) -> None:
        if self.closed:
            raise _Gone
        text = encode(frame)
        deadline = 3 * self.ping_s

        # The deadline covers the write itself, not the wait for the lock: a sender queued behind
        # slow but progressing writes is not killed, and a stuck write's own deadline closes the
        # socket, after which every queued sender finds it closed.
        try:
            async with self._lock:
                if self.closed:
                    raise _Gone
                await within(self._socket.send(text), deadline, self._sleep)
        except TimeoutError:
            self._shut(CLOSE_INTERNAL, f"a send to the connector took over {deadline} s")
            raise _Gone from None
        except _Gone:
            raise
        except Exception as exc:  # the socket failed: the peer is gone
            _log.info("account %s: a send failed (%s)", self.account, type(exc).__name__)
            self._shut(CLOSE_INTERNAL, "a send to the connector failed")
            raise _Gone from None

    async def _send_quietly(self, frame: Frame) -> None:
        with contextlib.suppress(_Gone):
            await self._send(frame)

    def _spawn(self, aw: Awaitable[None]) -> None:
        task = asyncio.ensure_future(aw)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(retrieve)

    # -- running --

    async def run(self) -> None:
        """Read and keep alive until the connection closes; then the socket close is awaited."""
        reader = asyncio.ensure_future(self._read())
        ticker = asyncio.ensure_future(self._tick())
        closed = asyncio.ensure_future(self._closed.wait())
        tasks = {reader, ticker, closed}
        for task in tasks:
            task.add_done_callback(retrieve)
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in (reader, ticker):
                if task.done() and not task.cancelled() and task.exception() is not None:
                    _log.error(
                        "account %s: the connection failed (%s)",
                        self.account,
                        type(task.exception()).__name__,
                    )
                    self._shut(CLOSE_INTERNAL, "the hub failed")
            self._shut(CLOSE_INTERNAL, "the connection ended")  # no-op when already closed
        finally:
            for pending in tasks:
                pending.cancel()
            # Not gather: cancelled while waiting, gather raises a CancelledError of its own,
            # and a host's cancel scope (anyio) would not know it for its own.
            await asyncio.wait(tasks)
            if not self.closed:  # cancelled from outside: the hub is stopping
                self._shut(CLOSE_GOING_AWAY, "the hub is stopping")
            await self._wait_closer()

    async def _read(self) -> None:
        # One message at a time, held only while `_take` runs: a slow path never keeps the
        # previous frame's text alive.
        while await self._take(await self._socket.receive()):
            pass

    async def _take(self, raw: str | bytes | None) -> bool:
        """Handle one message from the connector; False once reading must stop."""
        if raw is None:
            self._shut(None, "")
            return False
        self._last_rx = self._clock()
        if isinstance(raw, bytes):
            self._shut(CLOSE_PROTOCOL, "binary frames are not part of the protocol")
            return False
        try:
            frame = decode(raw)
        except FrameTooBig:
            self._shut(CLOSE_TOO_BIG, "a frame was over the size limit")
            return False
        except ProtocolError as exc:
            if exc.frame_id is None:
                _log.info("account %s: the connector broke the protocol", self.account)
                self._shut(CLOSE_PROTOCOL, "the connector sent a frame that broke the protocol")
                return False
            self._cut(exc.frame_id, "protocol", "a frame that broke the protocol")
            return True
        del raw
        if isinstance(frame, Ping):
            try:
                await self._send(Pong())
            except _Gone:
                return False
        elif isinstance(frame, Pong):
            pass
        elif isinstance(frame, Unknown):
            _log.info("account %s: dropped a frame of unknown type %s", self.account, frame.t)
        elif isinstance(frame, Error) and frame.id is None:
            _log.info("account %s: the connector reported %s", self.account, frame.code)
        elif isinstance(frame, Head | Chunk | End | Error):
            self._route(frame)
        else:  # hello, welcome, request or cancel: never sent by a connector once welcomed
            _log.info("account %s: the connector sent a %s frame", self.account, _kind(frame))
            self._shut(CLOSE_PROTOCOL, "the connector sent a frame only the hub sends")
            return False
        return True

    def _route(self, frame: Reply) -> None:
        assert frame.id is not None
        handle = self._inflight.get(frame.id)
        if handle is None:
            self.dropped += 1
            _log.debug("account %s: dropped a %s frame for no request", self.account, _kind(frame))
            return
        problem = handle._offer(frame)
        if problem is not None:
            self._cut(frame.id, problem, f"a {_kind(frame)} frame it could not take")
        elif handle._finished:
            del self._inflight[frame.id]

    def _cut(self, request_id: str, code: Failure, why: str) -> None:
        """End one request on the hub's side and cancel it on the connector's."""
        handle = self._inflight.pop(request_id, None)
        if handle is None:
            self.dropped += 1
            return
        _log.info("account %s: request %s cut (%s): %s", self.account, request_id, code, why)
        handle._fail(code)
        self._spawn(self._send_quietly(Cancel(request_id)))

    async def _tick(self) -> None:
        while True:
            await self._sleep(self.ping_s)
            idle = 3 * self.ping_s
            if self._clock() - self._last_rx >= idle:
                self._shut(CLOSE_INTERNAL, f"no frame from the connector for {idle} s")
                return
            if not await self._still_valid():
                self._shut(CLOSE_BAD_TOKEN, "the pairing token was revoked")
                return

    # -- closing --

    async def close(self, code: int, reason: str) -> None:
        """Close the socket with `code` (once); requests in flight fail as `connector_lost`."""
        self._shut(code, reason)
        await self._wait_closer()

    def _shut(self, code: int | None, reason: str) -> None:
        """Mark closed, fail what is in flight, leave the registry, and start the socket close
        (`code` None: the peer is already gone)."""
        if self.closed:
            return
        self.close_code = code
        self._closed.set()
        handles = list(self._inflight.values())
        self._inflight.clear()
        for handle in handles:
            handle._fail("connector_lost")
        self._on_close(self)
        for task in list(self._tasks):
            task.cancel()
        if code is not None:
            _log.info("account %s: connection closed with %s: %s", self.account, code, reason)
            self._closer = asyncio.ensure_future(self._close_socket(code, reason))
            self._closer.add_done_callback(retrieve)
        else:
            _log.info("account %s: the connector went away", self.account)

    async def _close_socket(self, code: int, reason: str) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self._socket.close(code, reason), CLOSE_TIMEOUT_S)

    async def _wait_closer(self) -> None:
        if self._closer is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(self._closer)


def _kind(frame: Frame | Unknown) -> str:
    return type(frame).__name__.lower()


class Registry:
    """One live connection per account; a newer one replaces the older (design §6.4)."""

    def __init__(self) -> None:
        self._live: dict[str, Connection] = {}

    def get(self, account: str) -> Connection | None:
        conn = self._live.get(account)
        return conn if conn is not None and not conn.closed else None

    def accounts(self) -> list[str]:
        """The accounts with a live connection (a closed one leaves at once)."""
        return sorted(self._live)

    async def attach(self, account: str, conn: Connection) -> None:
        """Make `conn` the account's live connection; the previous one is closed with 4001 and
        its requests in flight fail as `connector_lost`."""
        if conn.account != account:
            raise ValueError("a connection is attached under its own account only")
        if conn.closed:
            return
        old = self._live.get(account)
        self._live[account] = conn
        conn._on_close = self._detach
        if old is not None and old is not conn:
            await old.close(CLOSE_REPLACED, "replaced by a newer connection for this account")

    def _detach(self, conn: Connection) -> None:
        if self._live.get(conn.account) is conn:
            del self._live[conn.account]
