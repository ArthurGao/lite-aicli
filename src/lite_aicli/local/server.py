"""`liteaicli serve` (design §5.6): an OpenAI-compatible loopback endpoint over the upstream layer.

It can spend the user's subscription, so every request passes the guards before routing and before
its body is read: Host (a loopback name with this port; against DNS rebinding) → no `Origin` and
no cross-site `Sec-Fetch-Site` (no browser page is a caller) → `OPTIONS` is 405 (no CORS, ever) →
the local token when one is set → a POST must be `Content-Type: application/json` (415) → the
`Content-Length` must be one number (400) of at most 8 MiB (413) → the body, read with a running
8 MiB limit (413) within `BODY_TIMEOUT_S` (408). Only then a route.

An event stream is passed through as it arrives; any other reply is held whole first (the layer
bounds it), so its failures are clean error replies. When a stream breaks off after the response
started, the app raises, so the server drops the connection: a truncated reply never looks
complete (uvicorn's traceback for it is filtered out; one warning line is logged here). Every
reply the layer opens is closed in a `finally` (normal end, client disconnect, error); the
disconnect watcher runs from before `open`, so a client that leaves cancels a pending call too.

Verified against Starlette 1.10.0 (`Route` treats a non-function endpoint as an ASGI app; the
router raises `HTTPException` 404/405 when `scope["app"]` is set; `Router.redirect_slashes`) and
uvicorn 0.55.0 (h11 protocol: an exception after `http.response.start` closes the transport; a
`send` after a disconnect is silently dropped, hence the disconnect watcher).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import sys
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

import anyio
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from lite_aicli.upstreams.base import UpstreamReply, reply_header_allowed
from lite_aicli.upstreams.errors import AicliError, error_body
from lite_aicli.upstreams.layer import UPSTREAM_HEADER, Upstreams

DEFAULT_PORT = 8761
MAX_BODY_BYTES = 8 * 1024 * 1024
BODY_TIMEOUT_S = 30.0  # the whole request body must arrive within this
LIMIT_CONCURRENCY = 64  # uvicorn answers 503 past this many connections and tasks
KEEP_ALIVE_S = 5
LOOPBACK_HOSTS = ("127.0.0.1", "::1")  # literals only: a name may resolve anywhere
TOKEN_WARNING = (
    "liteaicli serve: LITEAICLI_LOCAL_TOKEN is not set; any program on this computer can use "
    "this endpoint (and the subscription behind it)."
)

_log = logging.getLogger(__name__)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_INVALID = "invalid_request_error"
_DIRECT_FETCH = (b"none", b"same-origin")
_UPSTREAM_KEY = UPSTREAM_HEADER.lower().encode()


class StreamBrokeOff(Exception):
    """Raised from the app when a reply fails after its response started, to cut the connection."""


class _DropBrokenStreams(logging.Filter):
    """Drops uvicorn's "Exception in ASGI application" record for a `StreamBrokeOff`.

    uvicorn 0.55.0 (h11 and httptools) logs any exception from the app with its traceback and then
    closes the transport; returning without completing the response would close it too, but logs
    an error line of its own. The cut is expected and already logged here as one warning line.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not isinstance(exc, StreamBrokeOff)


_DROP_BROKEN_STREAMS = _DropBrokenStreams()


def _quiet_broken_streams() -> None:
    # A logger's filters survive uvicorn's dictConfig (it replaces handlers, adds filters only).
    logger = logging.getLogger("uvicorn.error")
    if _DROP_BROKEN_STREAMS not in logger.filters:
        logger.addFilter(_DROP_BROKEN_STREAMS)


async def _send_json(
    send: Send,
    status: int,
    payload: dict[str, Any],
    extra: tuple[tuple[bytes, bytes], ...] = (),
) -> None:
    data = json.dumps(payload).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(data)).encode()),
        *extra,
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": data, "more_body": False})


async def _send_error(
    send: Send,
    status: int,
    message: str,
    type_: str = _INVALID,
    extra: tuple[tuple[bytes, bytes], ...] = (),
) -> None:
    await _send_json(send, status, error_body(message, type_), extra)


def _values(scope: Scope, name: bytes) -> list[bytes]:
    return [v for k, v in scope["headers"] if k.lower() == name]


class _Guard:
    """The checks every request passes before routing; runs before the body is read."""

    def __init__(self, app: ASGIApp, *, port: int, local_token: str | None) -> None:
        self._app = app
        self._hosts = frozenset(
            f"{name}:{port}".encode() for name in ("127.0.0.1", "localhost", "[::1]")
        )
        self._token = local_token.encode() if local_token is not None else None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._app(scope, receive, send)
            return
        if scope["type"] != "http":  # no websocket is served
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        hosts = _values(scope, b"host")
        if len(hosts) != 1 or hosts[0].lower() not in self._hosts:
            await _send_error(send, 421, "host not allowed")
            return
        sites = _values(scope, b"sec-fetch-site")
        if _values(scope, b"origin") or any(s.lower() not in _DIRECT_FETCH for s in sites):
            await _send_error(send, 403, "browser requests are not allowed")
            return
        if scope["method"] == "OPTIONS":
            await _send_error(send, 405, "method not allowed")
            return
        if self._token is not None and not self._authorized(scope):
            await _send_error(
                send,
                401,
                "a valid local token is required",
                extra=((b"www-authenticate", b"Bearer"),),
            )
            return
        if scope["method"] == "POST" and not _is_json(scope):
            await _send_error(send, 415, "the request body must be application/json")
            return
        lengths = _values(scope, b"content-length")
        try:
            declared = [int(v) for v in lengths]
        except ValueError:
            declared = [-1]
        if any(n < 0 for n in declared) or len(set(declared)) > 1:
            await _send_error(send, 400, "the Content-Length header is not a number")
            return
        if declared and declared[0] > MAX_BODY_BYTES:
            await _send_error(send, 413, "the request body is larger than 8 MiB")
            return
        try:
            with anyio.fail_after(BODY_TIMEOUT_S):
                body = await _read_body(receive)
        except _TooLarge:
            await _send_error(send, 413, "the request body is larger than 8 MiB")
            return
        except TimeoutError:
            await _send_error(send, 408, "the request body did not arrive in time")
            return
        if body is None:  # the client went away while sending
            return
        await self._app(scope, _replay(body, receive), send)

    def _authorized(self, scope: Scope) -> bool:
        assert self._token is not None
        values = _values(scope, b"authorization")
        if len(values) != 1:
            return False
        scheme, sep, given = values[0].partition(b" ")
        if not sep or scheme.lower() != b"bearer":
            return False
        return hmac.compare_digest(given, self._token)


def _is_json(scope: Scope) -> bool:
    """Exactly one Content-Type, `application/json` with or without parameters."""
    values = _values(scope, b"content-type")
    if len(values) != 1:
        return False
    return values[0].split(b";", 1)[0].strip().lower() == b"application/json"


class _TooLarge(Exception):
    pass


async def _read_body(receive: Receive) -> bytes | None:
    """The whole body, or None on a disconnect; `_TooLarge` as soon as it passes the limit."""
    parts: list[bytes] = []
    size = 0
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        part: bytes = message.get("body", b"")
        size += len(part)
        if size > MAX_BODY_BYTES:
            raise _TooLarge
        parts.append(part)
        if not message.get("more_body", False):
            return b"".join(parts)


def _replay(body: bytes, receive: Receive) -> Receive:
    done = False

    async def replay() -> Message:
        nonlocal done
        if not done:
            done = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


class _ChatCompletions:
    """`POST /v1/chat/completions` as a plain ASGI app (Starlette routes to it as one)."""

    def __init__(self, layer: Upstreams) -> None:
        self._layer = layer

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        message = await receive()  # the guard's replay: the whole body in one message
        body: bytes = message.get("body", b"")
        names = _values(scope, _UPSTREAM_KEY)
        if len(names) > 1:
            await _send_error(send, 400, f"the {UPSTREAM_HEADER} header is repeated")
            return
        upstream = names[0].decode("latin-1") if names else None
        # The watcher runs from before `open`: a non-streamed call runs entirely inside it, and a
        # client that leaves meanwhile cancels it (the layer logs it as cancelled).
        reply: UpstreamReply | None = None
        broke = False
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(_watch_disconnect, receive, tg.cancel_scope)
                try:
                    reply = await self._open(body, upstream, send)
                    if reply is not None:
                        broke = await _pump(reply, send)
                finally:
                    tg.cancel_scope.cancel()
        finally:
            if reply is not None:
                with anyio.CancelScope(shield=True):
                    await reply.aclose()
        if broke:
            raise StreamBrokeOff("the reply broke off after the response started") from None

    async def _open(self, body: bytes, upstream: str | None, send: Send) -> UpstreamReply | None:
        """The layer's reply, or None once an error reply has been sent."""
        try:
            return await self._layer.open(body, upstream=upstream)
        except AicliError as exc:
            await _send_json(send, exc.status, exc.body())
        except Exception as exc:
            _log.error("unexpected error opening a request (%s)", type(exc).__name__)
            await _send_error(send, 500, "internal error", "liteaicli_error")
        return None


async def _watch_disconnect(receive: Receive, scope: anyio.CancelScope) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
    scope.cancel()


def _reply_headers(reply: UpstreamReply) -> list[tuple[bytes, bytes]]:
    headers: list[tuple[bytes, bytes]] = []
    for name, value in reply.headers.items():
        if not reply_header_allowed(name):
            continue
        try:
            headers.append((name.lower().encode("latin-1"), value.encode("latin-1")))
        except UnicodeEncodeError:
            continue
    return headers


def _is_sse(reply: UpstreamReply) -> bool:
    content_type = reply.headers.get("content-type", "")
    return content_type.split(";", 1)[0].strip().lower() == "text/event-stream"


async def _pump(reply: UpstreamReply, send: Send) -> bool:
    """Send the reply; True when it failed after the response started.

    An event stream is sent as it arrives, starting with its first non-empty chunk, so a failure
    before any byte (an `OverLimit` on the first chunk, a lost upstream) is still a clean error
    reply. Any other reply is held whole first (the layer bounds it by `max_reply_bytes`), so
    every failure of it is a clean error reply.
    """
    if not _is_sse(reply):
        return await _send_whole(reply, send)
    started = False

    async def start() -> None:
        nonlocal started
        started = True
        await send(
            {
                "type": "http.response.start",
                "status": reply.status,
                "headers": _reply_headers(reply),
            }
        )

    try:
        async for chunk in reply.chunks:
            if not chunk:
                continue
            if not started:
                await start()
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
    except Exception as exc:
        if started:
            _log.warning("a reply broke off after the response started (%s)", type(exc).__name__)
            return True
        await _send_failure(send, exc)
        return False
    if not started:
        await start()
    await send({"type": "http.response.body", "body": b"", "more_body": False})
    return False


async def _send_whole(reply: UpstreamReply, send: Send) -> bool:
    try:
        payload = b"".join([chunk async for chunk in reply.chunks])
    except Exception as exc:
        await _send_failure(send, exc)
        return False
    headers = [*_reply_headers(reply), (b"content-length", str(len(payload)).encode())]
    await send({"type": "http.response.start", "status": reply.status, "headers": headers})
    await send({"type": "http.response.body", "body": payload, "more_body": False})
    return False


async def _send_failure(send: Send, exc: Exception) -> None:
    if isinstance(exc, AicliError):
        await _send_json(send, exc.status, exc.body())
    else:
        _log.error("unexpected error reading a reply (%s)", type(exc).__name__)
        await _send_error(send, 500, "internal error", "liteaicli_error")


async def _http_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, HTTPException)
    message = {404: "not found", 405: "method not allowed"}.get(exc.status_code, exc.detail)
    return JSONResponse(error_body(message, _INVALID), status_code=exc.status_code)


def create_app(
    upstreams: Upstreams, *, port: int = DEFAULT_PORT, local_token: str | None = None
) -> Starlette:
    """The endpoint for `port` (the Host check names it). The caller owns `upstreams`."""
    if local_token is not None and not local_token:
        raise ValueError("local_token must be None or a non-empty string")
    _quiet_broken_streams()

    async def models(request: Request) -> Response:
        return JSONResponse({"object": "list", "data": upstreams.models()})

    app = Starlette(
        routes=[
            Route("/v1/chat/completions", _ChatCompletions(upstreams), methods=["POST"]),
            Route("/v1/models", models, methods=["GET"]),
        ],
        middleware=[Middleware(_Guard, port=port, local_token=local_token)],
        exception_handlers={404: _http_error, 405: _http_error},
    )
    app.router.redirect_slashes = False
    return app


def run(
    upstreams: Upstreams,
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
    local_token: str | None = None,
) -> None:
    """Serve on loopback until stopped, then close `upstreams`.

    A host other than 127.0.0.1 or ::1, or a port outside 1..65535, is a ValueError.
    """
    if host not in LOOPBACK_HOSTS:
        raise ValueError(f"serve binds loopback only ({', '.join(LOOPBACK_HOSTS)})")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError("the port must be in 1..65535")
    import uvicorn

    app = create_app(upstreams, port=port, local_token=local_token)
    if local_token is None:
        print(TOKEN_WARNING, file=sys.stderr)
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        proxy_headers=False,
        server_header=False,
        limit_concurrency=LIMIT_CONCURRENCY,
        timeout_keep_alive=KEEP_ALIVE_S,
        # uvicorn's default logging: startup lines and one access line per request
        # (method, path, status); never a header value or a body.
    )
    asyncio.run(_serve(uvicorn.Server(config), upstreams))


async def _serve(server: Any, upstreams: Upstreams) -> None:
    try:
        await server.serve()
    finally:
        await upstreams.aclose()
