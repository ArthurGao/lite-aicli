"""The facade (design §6.2, §6.3): an OpenAI-compatible endpoint per account for the host's code.

`POST /a/{account}/v1/chat/completions` and `GET /a/{account}/v1/models`, plain ASGI apps that
Starlette routes to. Every request passes the guards in this order before anything else: the
path's account is well formed (404) → no forwarding header and no `Origin` (403: a request that
passed a proxy or came from a browser page did not come from the host's own code) → the peer is a
loopback address or listed in `facade_peers` (403; no header ever widens this) → exactly one
`Authorization: Bearer <facade key>`, compared in constant time (401). A chat request then must
be `Content-Type: application/json` (415) with a body of at most 8 MiB (413) read within
`BODY_TIMEOUT_S` (408), parsed strictly: one JSON object, no repeated top-level key and no case
variant of a key the hub or the connector reads, finite numbers only, a string `model` (400).

Every error the facade makes has the OpenAI shape and a fixed message: nothing from the request
(path, headers, body) and nothing the connector wrote is echoed, apart from the account once it
passed its check. An `error` frame is answered with its status and type and the hub's own message
for its code.

The upstream is the one `X-LiteAICLI-Upstream` names (it must be in the connector's `hello`), or
the one upstream whose models list the requested model; the request is then checked against that
upstream's models and features before it is sent. The `request` frame carries the body unchanged,
`Content-Type` and nothing else from the host's request. A `head` starts the reply (its status and
allowlisted headers, plus `X-LiteAICLI-Account`, `-Upstream` and `-Connector`); chunks are passed
through as they come. A reply that fails after its head (an `error` frame, a lost connector, a
slow-reader cut) is cut: the app raises `ReplyCut`, so the server closes the connection without
the final chunk and the host never sees a complete-looking reply. A host that disconnects cancels
the request (`cancel` frame).

Verified against Starlette 1.10.0 (`Route` treats a non-function endpoint as an ASGI app;
`ServerErrorMiddleware` re-raises once the response started) and uvicorn 0.55.0 (h11 and
httptools: an exception after `http.response.start` closes the transport; a `send` after a
disconnect is dropped silently and `receive` then gives `http.disconnect`).
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import logging
import math
import re
import weakref
from collections.abc import Awaitable, Callable, Iterable, Mapping, MutableMapping
from typing import Any

import anyio

from lite_aicli.hub.registry import Connection, HubRequestError, Registry, RequestHandle
from lite_aicli.protocol import (
    Chunk,
    End,
    Error,
    Head,
    Hello,
    ProtocolError,
    Request,
    UpstreamInfo,
)

_log = logging.getLogger(__name__)

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

MAX_BODY_BYTES = 8 * 1024 * 1024
BODY_TIMEOUT_S = 30.0  # the whole request body must arrive within this
DEFAULT_HEAD_TIMEOUT_S = 300.0
CHAT_PATH = "/v1/chat/completions"
UPSTREAM_HEADER = b"x-liteaicli-upstream"

ACCOUNT = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")
_UPSTREAM_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,62}")

_FORWARDING = frozenset({b"forwarded", b"x-real-ip", b"via", b"origin"})
_FORWARDING_PREFIX = b"x-forwarded-"

# The reply headers a head may carry to the host (as the connector's allowlist, design §5.3);
# anything else, the hub's own `x-liteaicli-*` names among them, is dropped.
_REPLY_HEADERS = frozenset({"content-type", "retry-after", "x-liteaicli-ignored-params"})
_REPLY_PREFIX = "x-llmgw-"

# Keys the hub or the connector reads, at the top level and inside two of its objects: a key equal
# to one of these after casefold() but not exactly it would mean different things to different
# JSON readers, so it is refused, as is a repeated key in those objects.
_READ_KEYS = ("model", "tools", "stream", "stream_options", "response_format", "messages")
_NESTED_READ_KEYS = {"response_format": ("type",), "stream_options": ("include_usage",)}

_INVALID = "invalid_request_error"

# The hub's own answer to each `error` frame code before a head: (status, type, message). The
# frame's own status, type and message are never used (a stolen-token connector must not choose
# what the host sees); design §6.3, and for the codes it does not list, the library's statuses.
_ERRORS: dict[str, tuple[int, str, str]] = {
    "busy": (429, "liteaicli_busy", "the upstream is busy; retry shortly"),
    "over_limit": (429, "liteaicli_over_limit", "a daily limit of this account is reached"),
    "upstream_unreachable": (
        502,
        "liteaicli_upstream_unreachable",
        "the connector could not reach its upstream",
    ),
    "not_allowed": (502, "liteaicli_not_allowed", "the connector does not allow this request"),
    "upstream_unknown": (502, "liteaicli_upstream_unknown", "the connector has no such upstream"),
    "unsupported_body": (502, "liteaicli_unsupported_body", "the upstream's reply is not text"),
    "protocol": (502, "liteaicli_protocol", "the connector broke the protocol"),
    "bad_request": (400, "liteaicli_bad_request", "the connector refused the request as invalid"),
    "model_not_allowed": (400, "liteaicli_model_not_allowed", "the requested model is not allowed"),
    "unsupported_feature": (
        400,
        "liteaicli_unsupported_feature",
        "the upstream does not support a feature the request uses",
    ),
    "usage_unavailable": (
        503,
        "liteaicli_usage_unavailable",
        "the connector could not record usage",
    ),
    "upstream_error": (502, "liteaicli_upstream_error", "the upstream failed"),
    "upstream_lost": (502, "liteaicli_upstream_lost", "the connector lost its upstream"),
}
_RETRY_AFTER = {"busy": ((b"retry-after", b"1"),)}
_BODILESS = (204, 304)

# The hub's own failures before a head: (status, type, message).
_FAILURES: dict[str, tuple[int, str, str]] = {
    "connector_offline": (
        503,
        "liteaicli_connector_offline",
        "no connector is online for this account",
    ),
    "connector_lost": (502, "liteaicli_connector_lost", "the connector went away"),
    "protocol": (502, "liteaicli_protocol", "the connector broke the protocol"),
    "slow_consumer": (502, "liteaicli_connector_lost", "the reply was cut"),
}


class ReplyCut(Exception):
    """Raised from the app when a reply fails after its head, so the server drops the connection
    without the final chunk."""


class _DropCutReplies(logging.Filter):
    """Drops uvicorn's "Exception in ASGI application" record for a `ReplyCut`: the cut is
    expected and already logged here as one line with its code."""

    def filter(self, record: logging.LogRecord) -> bool:
        exc = record.exc_info[1] if record.exc_info else None
        return not isinstance(exc, ReplyCut)


_DROP_CUT_REPLIES = _DropCutReplies()


def quiet_cut_replies() -> None:
    # A logger's filters survive uvicorn's dictConfig (it replaces handlers, adds filters only).
    logger = logging.getLogger("uvicorn.error")
    if _DROP_CUT_REPLIES not in logger.filters:
        logger.addFilter(_DROP_CUT_REPLIES)


class _Refused(Exception):
    """A request refused before it reached a connector: status, type, fixed message."""

    def __init__(
        self,
        status: int,
        message: str,
        type_: str = _INVALID,
        extra: tuple[tuple[bytes, bytes], ...] = (),
    ) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.extra = extra


def error_body(message: str, type_: str) -> dict[str, Any]:
    """The OpenAI-shaped error body every facade error has."""
    return {"error": {"message": message, "type": type_, "param": None, "code": None}}


async def _send_json(
    send: Send, status: int, payload: Any, extra: Iterable[tuple[bytes, bytes]] = ()
) -> None:
    data = json.dumps(payload).encode()
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(data)).encode()),
        *extra,
    ]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": data, "more_body": False})


async def _send_refusal(send: Send, refusal: _Refused) -> None:
    await _send_json(send, refusal.status, error_body(refusal.message, refusal.type), refusal.extra)


def _values(scope: Scope, name: bytes) -> list[bytes]:
    return [v for k, v in scope["headers"] if k.lower() == name]


def parse_peers(peers: Iterable[str]) -> frozenset[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """`facade_peers` as addresses: each must be one IP address literal (no network, no name)."""
    if isinstance(peers, str):
        raise ValueError("facade_peers must be a sequence of IP address strings, not one string")
    out: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
    for peer in peers:
        if not isinstance(peer, str):
            raise ValueError("facade_peers must hold IP address strings")
        try:
            out.add(ipaddress.ip_address(peer))
        except ValueError:
            raise ValueError("each of facade_peers must be one IP address literal") from None
    return frozenset(out)


class Facade:
    """The two facade routes over one registry; `chat` and `models` are ASGI apps."""

    def __init__(
        self,
        registry: Registry,
        facade_key: str,
        *,
        facade_peers: Iterable[str] = (),
        head_timeout_s: float = DEFAULT_HEAD_TIMEOUT_S,
    ) -> None:
        if not isinstance(facade_key, str) or not facade_key:
            raise ValueError("facade_key must be a non-empty string")
        if not head_timeout_s > 0 or not math.isfinite(head_timeout_s):
            raise ValueError("head_timeout_s must be a positive number")
        self._registry = registry
        self._key = facade_key.encode("utf-8")
        self._peers = parse_peers(facade_peers)
        self._head_timeout_s = float(head_timeout_s)
        # Requests in flight per upstream of each live connection (admission, max_concurrency).
        self._slots: weakref.WeakKeyDictionary[Connection, dict[str, int]] = (
            weakref.WeakKeyDictionary()
        )
        quiet_cut_replies()

    # -- guards --

    def _guard(self, scope: Scope) -> str:
        """The request's account once every guard passed; `_Refused` otherwise."""
        account = scope.get("path_params", {}).get("account")
        if not isinstance(account, str) or ACCOUNT.fullmatch(account) is None:
            raise _Refused(404, "not found")
        names = [k.lower() for k, _ in scope["headers"]]
        if any(n in _FORWARDING or n.startswith(_FORWARDING_PREFIX) for n in names):
            raise _Refused(403, "the facade serves only the host's own processes")
        if not self._peer_allowed(scope.get("client")):
            raise _Refused(403, "the facade serves only the host's own processes")
        if not self._authorized(scope):
            raise _Refused(
                401, "a valid facade key is required", extra=((b"www-authenticate", b"Bearer"),)
            )
        return account

    def _peer_allowed(self, client: Any) -> bool:
        if not client:
            return False
        try:
            address = ipaddress.ip_address(client[0])
        except (ValueError, TypeError):
            return False
        return address.is_loopback or address in self._peers

    def _authorized(self, scope: Scope) -> bool:
        values = _values(scope, b"authorization")
        if len(values) != 1:
            return False
        scheme, sep, given = values[0].partition(b" ")
        if not sep or scheme.lower() != b"bearer":
            return False
        return hmac.compare_digest(given, self._key)

    def _live(self, account: str) -> Connection:
        conn = self._registry.get(account)
        if conn is None:
            raise _failure("connector_offline")
        return conn

    # -- GET /a/{account}/v1/models --

    async def models(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            account = self._guard(scope)
            conn = self._live(account)
            if not await conn.still_valid():  # a revoke since the last ping tick
                raise _failure("connector_offline")
        except _Refused as refusal:
            await _send_refusal(send, refusal)
            return
        data = [
            {"id": model, "object": "model", "owned_by": up.name}
            for up in conn.hello.upstreams
            for model in up.models
        ]
        await _send_json(send, 200, {"object": "list", "data": data})

    # -- POST /a/{account}/v1/chat/completions --

    async def chat(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            account = self._guard(scope)
            body = await _read_body(scope, receive)
            if body is None:  # the host went away while sending
                return
            text, parsed = _parse(body)
            named = _upstream_header(scope)
            conn = self._live(account)
            upstream = _choose(conn.hello, parsed, named)
            _check_features(upstream, parsed)
            slots = self._slots.setdefault(conn, {})
            if slots.get(upstream.name, 0) >= upstream.max_concurrency:
                raise _Refused(429, _ERRORS["busy"][2], "liteaicli_busy", _RETRY_AFTER["busy"])
        except _Refused as refusal:
            await _send_refusal(send, refusal)
            return
        # Held from admission until the exchange is over, whatever ends it.
        slots[upstream.name] = slots.get(upstream.name, 0) + 1
        frame = Request(
            "r", named, "POST", CHAT_PATH, (("content-type", "application/json"),), text
        )
        del body, text, parsed
        added = (
            (b"x-liteaicli-account", account.encode()),
            (b"x-liteaicli-upstream", upstream.name.encode()),
            (b"x-liteaicli-connector", conn.hello.connector.encode()),
        )
        try:
            await _Exchange(conn, account, frame, added, self._head_timeout_s).run(receive, send)
        finally:
            slots[upstream.name] -= 1


def _failure(code: str) -> _Refused:
    status, type_, message = _FAILURES[code]
    return _Refused(status, message, type_)


class _TooLarge(Exception):
    pass


async def _read_body(scope: Scope, receive: Receive) -> bytes | None:
    """The whole body, or None on a disconnect; `_Refused` for 415, 400, 413 or 408."""
    types = _values(scope, b"content-type")
    if len(types) != 1 or types[0].split(b";", 1)[0].strip().lower() != b"application/json":
        raise _Refused(415, "the request body must be application/json")
    lengths = _values(scope, b"content-length")
    try:
        declared = [int(v) for v in lengths]
    except ValueError:
        declared = [-1]
    if any(n < 0 for n in declared) or len(set(declared)) > 1:
        raise _Refused(400, "the Content-Length header is not a number")
    if declared and declared[0] > MAX_BODY_BYTES:
        raise _Refused(413, "the request body is larger than 8 MiB")
    try:
        with anyio.fail_after(BODY_TIMEOUT_S):
            return await _receive_body(receive)
    except _TooLarge:
        raise _Refused(413, "the request body is larger than 8 MiB") from None
    except TimeoutError:
        raise _Refused(408, "the request body did not arrive in time") from None


async def _receive_body(receive: Receive) -> bytes | None:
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


def _refuse_constant(name: str) -> Any:
    raise ValueError("not JSON")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e999 overflows to infinity
        raise ValueError("not a finite number")
    return value


def _ambiguous(pairs: list[tuple[str, Any]], read: tuple[str, ...]) -> bool:
    if len({k for k, _ in pairs}) != len(pairs):
        return True
    folded = {k.casefold(): k for k in read}
    return any(folded.get(k.casefold(), k) != k for k, _ in pairs)


def _parse(body: bytes) -> tuple[str, dict[str, Any]]:
    """The body as text and as a JSON object whose read keys are unique and unambiguous."""
    pairs_of: dict[int, list[tuple[str, Any]]] = {}  # id of each parsed object -> its pairs

    def pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        pairs_of[id(obj)] = pairs  # the objects looked up stay alive, so their ids stay theirs
        return obj

    decoder = json.JSONDecoder(
        object_pairs_hook=pairs_hook, parse_constant=_refuse_constant, parse_float=_finite_float
    )
    try:
        text = body.decode("utf-8")
        parsed = decoder.decode(text)
    except (ValueError, RecursionError):
        raise _Refused(400, "the request body is not valid JSON") from None
    if not isinstance(parsed, dict):
        raise _Refused(400, "the request body must be a JSON object")
    if _ambiguous(pairs_of[id(parsed)], _READ_KEYS):
        raise _Refused(400, "the request body repeats a top-level key or varies one in case")
    for field, read in _NESTED_READ_KEYS.items():
        value = parsed.get(field)
        if isinstance(value, dict) and _ambiguous(pairs_of[id(value)], read):
            raise _Refused(400, "the request body repeats a key or varies one in case")
    if not isinstance(parsed.get("model"), str):
        raise _Refused(400, "the request body must name a model as a string")
    return text, parsed


def _upstream_header(scope: Scope) -> str | None:
    values = _values(scope, UPSTREAM_HEADER)
    if not values:
        return None
    if len(values) > 1:
        raise _Refused(400, "the X-LiteAICLI-Upstream header is repeated")
    name = values[0].decode("latin-1")
    if _UPSTREAM_NAME.fullmatch(name) is None:
        raise _Refused(400, "the X-LiteAICLI-Upstream header is not an upstream name")
    return name


def _choose(hello: Hello, parsed: Mapping[str, Any], named: str | None) -> UpstreamInfo:
    model = parsed["model"]
    if named is not None:
        found = [u for u in hello.upstreams if u.name == named]
        if not found:
            raise _Refused(400, "the connector has no upstream of that name")
        if model not in found[0].models:
            raise _Refused(
                400,
                "the requested model is not in that upstream's model list",
                "liteaicli_model_not_allowed",
            )
        return found[0]
    listing = [u for u in hello.upstreams if model in u.models]
    if not listing:
        raise _Refused(
            400,
            "no upstream of the connector lists the requested model",
            "liteaicli_model_not_allowed",
        )
    if len(listing) > 1:
        raise _Refused(
            400, "several upstreams list the requested model: name one with X-LiteAICLI-Upstream"
        )
    return listing[0]


def _check_features(up: UpstreamInfo, parsed: Mapping[str, Any]) -> None:
    response_format = parsed.get("response_format")
    wanted = [
        ("tools", bool(parsed.get("tools"))),
        (
            "structured",
            isinstance(response_format, Mapping)
            and response_format.get("type") in ("json_schema", "json_object"),
        ),
        ("stream", parsed.get("stream") is True),
    ]
    for feature, asked in wanted:
        if asked and feature not in up.features:
            raise _Refused(
                400, f"the upstream does not support `{feature}`", "liteaicli_unsupported_feature"
            )


def _reply_headers(head: Head) -> list[tuple[bytes, bytes]]:
    headers: list[tuple[bytes, bytes]] = []
    for name, value in head.headers:
        lower = name.lower()
        if lower not in _REPLY_HEADERS and not lower.startswith(_REPLY_PREFIX):
            continue
        try:
            headers.append((lower.encode("latin-1"), value.encode("latin-1")))
        except UnicodeEncodeError:
            continue
    return headers


class _Exchange:
    """One request to a connector and its reply to the host."""

    def __init__(
        self,
        conn: Connection,
        account: str,
        frame: Request,
        added: tuple[tuple[bytes, bytes], ...],
        head_timeout_s: float,
    ) -> None:
        self._conn = conn
        self._account = account
        self._frame: Request | None = frame
        self._added = added
        self._head_timeout_s = head_timeout_s
        self._handle: RequestHandle | None = None
        self._cut: str | None = None

    async def run(self, receive: Receive, send: Send) -> None:
        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(_watch_disconnect, receive, tg.cancel_scope)
                try:
                    await self._serve(send)
                finally:
                    tg.cancel_scope.cancel()
        finally:
            if self._handle is not None:
                with anyio.CancelScope(shield=True):
                    await self._handle.cancel()  # a no-op once the reply ended
        if self._cut is not None:
            _log.info("account %s: a reply was cut after its head (%s)", self._account, self._cut)
            raise ReplyCut("the reply was cut after its head") from None

    async def _serve(self, send: Send) -> None:
        frame, self._frame = self._frame, None
        assert frame is not None
        try:
            self._handle = await self._conn.request(frame)
        except HubRequestError as exc:
            await _send_refusal(send, _failure(exc.code))
            return
        except ProtocolError:  # the body cannot travel in one frame (escaping made it too large)
            await _send_refusal(send, _Refused(413, "the request body is too large to forward"))
            return
        finally:
            del frame
        handle = self._handle
        try:
            first = await asyncio.wait_for(handle.next(), self._head_timeout_s)
        except TimeoutError:  # `run` cancels the request on the way out
            await _send_refusal(
                send, _Refused(504, "the connector sent no reply in time", "liteaicli_timeout")
            )
            return
        except HubRequestError as exc:
            if exc.code != "cancelled":
                await _send_refusal(send, _failure(exc.code))
            return
        if isinstance(first, Error):
            await _send_refusal(send, _error_refusal(first))
            return
        if not isinstance(first, Head) or first.status < 200:  # no informational heads
            await _send_refusal(send, _failure("protocol"))
            return  # `run` cancels the request on the way out
        if first.status in _BODILESS:
            await self._bodiless(handle, first, send)
            return
        await send(
            {
                "type": "http.response.start",
                "status": first.status,
                "headers": [*_reply_headers(first), *self._added],
            }
        )
        self._cut = await _pump(handle, send)

    async def _bodiless(self, handle: RequestHandle, head: Head, send: Send) -> None:
        """A 204 or 304 reply: held until its end, so chunk data (which the status forbids)
        is still a clean 502 `protocol`."""
        while True:
            try:
                item = await handle.next()
            except HubRequestError as exc:
                if exc.code != "cancelled":
                    await _send_refusal(send, _failure(exc.code))
                return
            if isinstance(item, Chunk) and not item.data:
                continue
            if not isinstance(item, End):
                refusal = _error_refusal(item) if isinstance(item, Error) else None
                await _send_refusal(send, refusal or _failure("protocol"))
                return
            await send(
                {
                    "type": "http.response.start",
                    "status": head.status,
                    "headers": [*_reply_headers(head), *self._added],
                }
            )
            await send({"type": "http.response.body", "body": b"", "more_body": False})
            return


def _error_refusal(frame: Error) -> _Refused:
    status, type_, message = _ERRORS.get(frame.code, _ERRORS["upstream_error"])
    return _Refused(status, message, type_, _RETRY_AFTER.get(frame.code, ()))


async def _pump(handle: RequestHandle, send: Send) -> str | None:
    """Pass the reply's chunks on; None once it ended, else why it was cut.

    Each write to the host races the request's cut, so a failure (a slow-reader cut while the
    host is not reading, a lost connector) cuts the reply even while `send` is blocked on a host
    that stopped reading.
    """
    cut = asyncio.ensure_future(handle.cut())
    try:
        while True:
            try:
                item = await handle.next()
            except HubRequestError as exc:
                return exc.code
            if isinstance(item, End):
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                return None
            if isinstance(item, Error):
                return item.code
            if not isinstance(item, Chunk):
                return "protocol"
            data = item.data.encode()
            del item
            sending = asyncio.ensure_future(
                send({"type": "http.response.body", "body": data, "more_body": True})
            )
            try:
                await asyncio.wait({sending, cut}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not sending.done():
                    sending.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await sending
            if sending.cancelled():
                return cut.result()
            sending.result()
    finally:
        cut.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cut


async def _watch_disconnect(receive: Receive, scope: anyio.CancelScope) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass
    scope.cancel()
