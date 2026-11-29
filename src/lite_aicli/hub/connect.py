"""The connect endpoint (design §4.1, §6.2, §6.4): a Starlette `WebSocketRoute` at `/connect`.

A connection is served only with the `liteaicli.v1` subprotocol (else accepted and closed 4426), a
pairing token the store knows (else accepted and closed 4401) and a `hello` within
`hello_timeout_s` (else 4400). The account is the token's, never the connector's word. Then it
gets `welcome` and replaces any older connection of that account in the registry.

The token is read from the one `Authorization: Bearer` header and kept in the closure that
re-checks it; the raw header also stays in the connection's ASGI scope for the connection's life
(the server owns the scope). It is never logged and no close reason carries anything from the
request. When
uvicorn runs the hub, its WebSocket implementation hands `websockets` the `uvicorn.error` logger,
which at DEBUG prints every handshake header (the token) and every frame (prompts and replies):
those DEBUG records are dropped by a filter on that logger.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path

import anyio.to_thread
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket

import lite_aicli
from lite_aicli.common import add_filter_once
from lite_aicli.hub.registry import DEFAULT_PING_S, Connection, Registry, Sleep, within
from lite_aicli.hub.tokens import TokenEntry, TokenStore
from lite_aicli.protocol import (
    CLOSE_BAD_TOKEN,
    CLOSE_GOING_AWAY,
    CLOSE_PROTOCOL,
    CLOSE_TOO_BIG,
    CLOSE_VERSION,
    SUBPROTOCOL,
    FrameTooBig,
    Hello,
    ProtocolError,
    decode,
)

_log = logging.getLogger(__name__)

HELLO_TIMEOUT_S = 10.0
_SERVER_LOGGERS = ("uvicorn.error",)


class _Socket:
    """Starlette's `WebSocket` as the registry's `Socket`."""

    def __init__(self, ws: WebSocket) -> None:
        self._ws = ws

    async def receive(self) -> str | bytes | None:
        message = await self._ws.receive()
        if message["type"] == "websocket.disconnect":
            return None
        text = message.get("text")
        if text is not None:
            return str(text)
        data = message.get("bytes")
        return bytes(data) if data is not None else b""

    async def send(self, text: str) -> None:
        await self._ws.send_text(text)

    async def close(self, code: int, reason: str) -> None:
        await self._ws.close(code, reason)


def _bearer(ws: WebSocket) -> str | None:
    """The token of the one `Authorization: Bearer <token>` header, or None. A handshake with an
    `Origin` header came from a browser page (the connector never sends one): None too."""
    if "origin" in ws.headers:
        return None
    values = ws.headers.getlist("authorization")
    if len(values) != 1:
        return None
    scheme, _, token = values[0].partition(" ")
    if scheme.lower() != "bearer" or not token or any(c.isspace() for c in token):
        return None
    return token


class _NoWebsocketsDebug(logging.Filter):
    """Drops DEBUG records that `websockets` writes to a server's logger: handshake headers
    (the pairing token) and frame contents (prompts and replies)."""

    def __init__(self) -> None:
        super().__init__()
        spec = importlib.util.find_spec("websockets")
        places = spec.submodule_search_locations if spec is not None else None
        self._root = str(Path(next(iter(places))).resolve()) if places else None
        self._verdicts: dict[str, bool] = {}  # by record pathname: whether it is websockets'

    def _in_websockets(self, pathname: str) -> bool:
        verdict = self._verdicts.get(pathname)
        if verdict is None:
            assert self._root is not None
            resolved = str(Path(pathname).resolve())
            verdict = resolved == self._root or resolved.startswith(self._root + os.sep)
            self._verdicts[pathname] = verdict
        return verdict

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno > logging.DEBUG or self._root is None:
            return True
        return not self._in_websockets(record.pathname)


_NO_WEBSOCKETS_DEBUG = _NoWebsocketsDebug()


def quiet_server_loggers() -> None:
    """Install the filter on the loggers ASGI servers hand to `websockets` (once each)."""
    for name in _SERVER_LOGGERS:
        add_filter_once(logging.getLogger(name), _NO_WEBSOCKETS_DEBUG)


class ConnectEndpoint:
    """Serves `/connect`: handshake, then the connection until it closes."""

    def __init__(
        self,
        registry: Registry,
        tokens: TokenStore,
        *,
        ping_s: int = DEFAULT_PING_S,
        hello_timeout_s: float = HELLO_TIMEOUT_S,
        sleep: Sleep = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(ping_s, bool) or not isinstance(ping_s, int) or not 1 <= ping_s <= 3600:
            raise ValueError("ping_s must be 1 to 3600")
        self.registry = registry
        self._tokens = tokens
        self._ping_s = ping_s
        self._hello_timeout_s = hello_timeout_s
        self._sleep = sleep
        self._clock = clock
        quiet_server_loggers()

    def _lookup(self, token: str) -> TokenEntry | None:
        try:
            return self._tokens.lookup(token)
        except Exception as exc:  # an untrusted token file refuses every token
            _log.warning("the token store failed (%s): token refused", type(exc).__name__)
            return None

    def _still_there(self, token: str, entry: TokenEntry) -> bool:
        try:
            return self._tokens.check_and_touch(token, entry)
        except Exception as exc:  # an untrusted token file refuses every token
            _log.warning("the token store failed (%s): token refused", type(exc).__name__)
            return False

    async def handle(self, ws: WebSocket) -> None:
        if SUBPROTOCOL not in ws.scope.get("subprotocols", []):
            await ws.accept()
            await ws.close(CLOSE_VERSION, "no common protocol version")
            return
        token = _bearer(ws)
        entry = await anyio.to_thread.run_sync(self._lookup, token) if token else None
        await ws.accept(subprotocol=SUBPROTOCOL)
        if token is None or entry is None:
            _log.info("a connector was refused: unknown or revoked pairing token")
            await ws.close(CLOSE_BAD_TOKEN, "the pairing token was refused")
            return
        sock = _Socket(ws)
        hello = await self._hello(sock, entry.account)
        if hello is None:
            return

        held: tuple[str, TokenEntry] = (token, entry)

        async def still_valid() -> bool:
            return await anyio.to_thread.run_sync(self._still_there, *held)

        del token
        conn = Connection(
            sock,
            account=entry.account,
            hello=hello,
            still_valid=still_valid,
            ping_s=self._ping_s,
            sleep=self._sleep,
            clock=self._clock,
        )
        try:
            if not await conn.send_welcome(lite_aicli.__version__):
                return
            await self.registry.attach(entry.account, conn)
            _log.info("account %s: connector %s connected", entry.account, hello.connector)
            await conn.run()
        finally:
            if not conn.closed:
                await conn.close(CLOSE_GOING_AWAY, "the hub is stopping")

    async def _hello(self, sock: _Socket, account: str) -> Hello | None:
        try:
            raw = await within(sock.receive(), self._hello_timeout_s, self._sleep)
        except TimeoutError:
            await sock.close(CLOSE_PROTOCOL, "no hello in time")
            return None
        if raw is None:
            return None
        try:
            frame = decode(raw) if isinstance(raw, str) else None
        except FrameTooBig:
            await sock.close(CLOSE_TOO_BIG, "a frame was over the size limit")
            return None
        except ProtocolError:
            frame = None
        if not isinstance(frame, Hello) or not _same_account(raw, account):
            await sock.close(CLOSE_PROTOCOL, "the first frame must be hello")
            return None
        return frame


def _same_account(raw: str | bytes, account: str) -> bool:
    """A `hello` may name no account; one that names another than the token's is refused."""
    named = json.loads(raw).get("account", account)  # decode() already accepted the text
    return bool(named == account)


def connect_route(
    registry: Registry,
    tokens: TokenStore,
    *,
    path: str = "/connect",
    ping_s: int = DEFAULT_PING_S,
    hello_timeout_s: float = HELLO_TIMEOUT_S,
    sleep: Sleep = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> WebSocketRoute:
    endpoint = ConnectEndpoint(
        registry,
        tokens,
        ping_s=ping_s,
        hello_timeout_s=hello_timeout_s,
        sleep=sleep,
        clock=clock,
    )
    return WebSocketRoute(path, endpoint.handle)
