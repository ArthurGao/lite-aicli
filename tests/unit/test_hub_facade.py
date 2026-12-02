"""The hub's facade and `liteaicli hub serve` (design §6.2, §6.3, §8).

Most tests drive `Hub.asgi()` by hand (full control over the request, the peer address, the
host's reads and its disconnect) with fake connectors: real `Connection`s over in-memory sockets,
attached to the hub's registry, whose frames the test writes. The cuts after a head are also run
on a real uvicorn with a real `websockets` connector, so the host's client sees the broken reply.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import socket
from collections.abc import AsyncIterator, Iterable, MutableMapping
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.routing import Mount
from typer.testing import CliRunner
from websockets.asyncio.client import connect as ws_connect
from websockets.typing import Subprotocol

from lite_aicli import cli
from lite_aicli.hub import app as hub_app
from lite_aicli.hub import facade
from lite_aicli.hub.app import Hub
from lite_aicli.hub.facade import MAX_BODY_BYTES, ReplyCut
from lite_aicli.hub.registry import QUEUE_BYTES, Connection
from lite_aicli.hub.tokens import FileTokenStore, InMemoryTokenStore
from lite_aicli.protocol import (
    ERROR_CODES,
    MAX_CHUNK,
    MAX_FRAME,
    SUBPROTOCOL,
    Cancel,
    Chunk,
    End,
    Error,
    Frame,
    Head,
    Hello,
    Request,
    UpstreamInfo,
    Welcome,
    decode,
    encode,
)
from lite_aicli.upstreams import layer

pytestmark = pytest.mark.posix  # the hub and connector run on POSIX only (design §15)

KEY = "k" * 40
CHAT = "/v1/chat/completions"
INJECTED = "INJECTED"
PING_S = 5

ALICE_HELLO = Hello(
    "1.0.0-alice",
    (
        UpstreamInfo("claude", "cli", ("m1", "shared"), ("tools", "structured", "stream"), 2),
        UpstreamInfo("ollama", "http", ("m2", "shared"), (), 1),
    ),
)
BOB_HELLO = Hello("2.0.0-bob", (UpstreamInfo("bob-up", "http", ("m1", "b1"), ("stream",), 1),))


def err(message: str, type_: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": type_, "param": None, "code": None}}


def body(**fields: Any) -> bytes:
    return json.dumps(
        {"model": "m1", "messages": [{"role": "user", "content": "hi"}]} | fields
    ).encode()


# ---- the host's side, by hand -------------------------------------------------------------------


class Raw:
    """One host request: its body parts, its disconnect, what the app sent. `stall_after` body
    messages, `send` hangs (a host that stopped reading)."""

    def __init__(self, parts: Iterable[bytes] = (b"",), stall_after: int | None = None) -> None:
        self.parts = list(parts)
        self.reads = 0
        self.sent: list[MutableMapping[str, Any]] = []
        self.disconnect = asyncio.Event()
        self.stall_after = stall_after
        self.stalled = asyncio.Event()

    async def receive(self) -> MutableMapping[str, Any]:
        self.reads += 1
        if self.parts:
            part = self.parts.pop(0)
            return {"type": "http.request", "body": part, "more_body": bool(self.parts)}
        await self.disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: MutableMapping[str, Any]) -> None:
        bodies = [m for m in self.sent if m["type"] == "http.response.body"]
        if self.stall_after is not None and len(bodies) >= self.stall_after:
            self.stalled.set()
            await asyncio.Event().wait()
        self.sent.append(message)

    @property
    def started(self) -> bool:
        return bool(self.sent)

    def status(self) -> int:
        start = self.sent[0]
        assert start["type"] == "http.response.start"
        status: int = start["status"]
        return status

    def headers(self) -> list[tuple[bytes, bytes]]:
        return list(self.sent[0]["headers"])

    def header(self, name: bytes) -> list[bytes]:
        return [v for k, v in self.headers() if k == name]

    def body(self) -> bytes:
        return b"".join(m.get("body", b"") for m in self.sent[1:])

    def json(self) -> Any:
        return json.loads(self.body())

    def ended(self) -> bool:
        return any(m.get("more_body") is False for m in self.sent[1:])


def scope(
    account: str = "alice",
    *,
    method: str = "POST",
    route: str = CHAT,
    headers: Iterable[tuple[bytes, bytes]] = (),
    auth: bytes | None = b"Bearer " + KEY.encode(),
    content_type: bytes | None = b"application/json",
    client: tuple[str, int] | None = ("127.0.0.1", 50000),
    prefix: str = "",
) -> dict[str, Any]:
    hs = list(headers)
    if auth is not None:
        hs.append((b"authorization", auth))
    if method == "POST" and content_type is not None:
        hs.append((b"content-type", content_type))
    path = f"{prefix}/a/{account}{route}"
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": hs,
        "client": client,
        "server": ("127.0.0.1", 8760),
    }


# ---- fake connectors ----------------------------------------------------------------------------


class MemSocket:
    """A connector's socket inside the hub: the test pushes the connector's frames and reads what
    the hub sent."""

    def __init__(self) -> None:
        self.incoming: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.sent: list[str] = []
        self.closed_with: tuple[int, str] | None = None

    def push(self, *frames: Frame) -> None:
        for frame in frames:
            self.incoming.put_nowait(encode(frame))

    def frames(self) -> list[Frame]:
        out: list[Frame] = []
        for text in self.sent:
            frame = decode(text)
            assert not isinstance(frame, Welcome | str)
            out.append(frame)  # type: ignore[arg-type]
        return out

    def requests(self) -> list[Request]:
        return [f for f in self.frames() if isinstance(f, Request)]

    def cancels(self) -> list[str]:
        return [f.id for f in self.frames() if isinstance(f, Cancel)]

    async def receive(self) -> str | bytes | None:
        return await self.incoming.get()

    async def send(self, text: str) -> None:
        self.sent.append(text)

    async def close(self, code: int, reason: str) -> None:
        if self.closed_with is None:
            self.closed_with = (code, reason)
        self.incoming.put_nowait(None)


class Valid:
    def __init__(self) -> None:
        self.ok = True

    async def __call__(self) -> bool:
        return self.ok


class Fake:
    def __init__(self, conn: Connection, sock: MemSocket, valid: Valid) -> None:
        self.conn, self.sock, self.valid = conn, sock, valid
        self.taken = 0

    async def request(self) -> Request:
        """The next request the hub sent this connector."""
        await until(lambda: len(self.sock.requests()) > self.taken)
        self.taken += 1
        return self.sock.requests()[self.taken - 1]


async def until(pred: Any, timeout: float = 3.0) -> None:
    async def wait() -> None:
        while not pred():
            await asyncio.sleep(0.002)

    await asyncio.wait_for(wait(), timeout)


@contextlib.asynccontextmanager
async def connectors(hub: Hub, **hellos: Hello) -> AsyncIterator[dict[str, Fake]]:
    fakes: dict[str, Fake] = {}
    tasks: list[asyncio.Task[None]] = []
    for account, hello in hellos.items():
        sock, valid = MemSocket(), Valid()
        conn = Connection(sock, account=account, hello=hello, still_valid=valid, ping_s=PING_S)
        await hub.registry.attach(account, conn)
        tasks.append(asyncio.create_task(conn.run()))
        fakes[account] = Fake(conn, sock, valid)
    try:
        yield fakes
    finally:
        for fake in fakes.values():
            await fake.conn.close(1001, "test over")
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def new_hub(**kwargs: Any) -> Hub:
    return Hub(InMemoryTokenStore(), KEY, ping_s=PING_S, **kwargs)


async def call(hub: Hub, sc: dict[str, Any], raw: Raw) -> None:
    await hub.asgi()(sc, raw.receive, raw.send)


def start(hub: Hub, sc: dict[str, Any], raw: Raw) -> asyncio.Task[None]:
    return asyncio.create_task(call(hub, sc, raw))


async def exchange(
    hub: Hub, fake: Fake, *replies: Frame, sc: dict[str, Any] | None = None, payload: bytes = b""
) -> tuple[Raw, Request, asyncio.Task[None]]:
    """Send one chat request, answer it with `replies` (ids filled in), wait for the app."""
    raw = Raw([payload or body()])
    task = start(hub, sc or scope(fake.conn.account), raw)
    req = await fake.request()
    fake.sock.push(*(_with_id(r, req.id) for r in replies))
    await asyncio.wait([task], timeout=3)
    return raw, req, task


def _with_id(frame: Frame, rid: str) -> Frame:
    if isinstance(frame, Head):
        return Head(rid, frame.status, frame.headers)
    if isinstance(frame, Chunk):
        return Chunk(rid, frame.data)
    if isinstance(frame, End):
        return End(rid)
    if isinstance(frame, Error):
        return Error(rid, frame.code, frame.status, frame.type, frame.message)
    return frame


SSE = (("content-type", "text/event-stream"),)


def injected(code: str, status: int, type_: str) -> Error:
    return Error(None, code, status, type_, INJECTED)


# ---- guards -------------------------------------------------------------------------------------


@pytest.mark.parametrize("account", ["Alice", "-a", "a" * 64, "a.b", "a%20b", "_a"])
async def test_a_malformed_account_is_404_before_any_other_check_or_read(account: str) -> None:
    hub = new_hub()
    raw = Raw([body()])
    await call(hub, scope(account, auth=None, headers=[(b"via", b"1.1 proxy")]), raw)
    assert (raw.status(), raw.json(), raw.reads) == (404, err("not found"), 0)
    assert account.encode() not in raw.body()


@pytest.mark.parametrize(
    "name",
    [
        b"forwarded",
        b"x-forwarded-for",
        b"x-forwarded-host",
        b"x-forwarded-proto",
        b"x-forwarded-port",
        b"X-Real-IP",
        b"via",
        b"origin",
    ],
)
@pytest.mark.parametrize("route", [CHAT, "/v1/models"])
async def test_each_forwarding_header_is_403_and_reaches_no_connector(
    name: bytes, route: str
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        method = "POST" if route == CHAT else "GET"
        sc = scope(method=method, route=route, headers=[(name, b"127.0.0.1")])
        await call(hub, sc, raw)
        assert raw.status() == 403
        assert raw.json() == err("the facade serves only the host's own processes")
        assert (raw.reads, fakes["alice"].sock.requests()) == (0, [])


@pytest.mark.parametrize(
    "client",
    [("10.0.0.5", 1), ("192.168.1.2", 1), ("::ffff:10.0.0.5", 1), ("testclient", 1), None],
)
async def test_a_peer_that_is_not_loopback_is_403(client: tuple[str, int] | None) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        await call(hub, scope(client=client), raw)
        assert (raw.status(), raw.json()) == (
            403,
            err("the facade serves only the host's own processes"),
        )
        assert fakes["alice"].sock.requests() == []


@pytest.mark.parametrize("client", ["127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"])
async def test_loopback_peers_are_served(client: str) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO):
        raw = Raw()
        await call(hub, scope(method="GET", route="/v1/models", client=(client, 1)), raw)
        assert raw.status() == 200


async def test_a_peer_listed_in_facade_peers_is_served_and_only_that_one() -> None:
    hub = new_hub(facade_peers=["10.0.0.5", "fd00::7"])
    async with connectors(hub, alice=ALICE_HELLO):
        for client, status in [("10.0.0.5", 200), ("fd00:0::7", 200), ("10.0.0.6", 403)]:
            raw = Raw()
            await call(hub, scope(method="GET", route="/v1/models", client=(client, 1)), raw)
            assert raw.status() == status, client


@pytest.mark.parametrize("peers", [["10.0.0.0/8"], ["localhost"], ["example.com"], ["1.2.3.4 "]])
def test_facade_peers_must_be_ip_literals(peers: list[str]) -> None:
    with pytest.raises(ValueError, match="IP address literal"):
        new_hub(facade_peers=peers)


def test_facade_peers_as_one_string_is_refused() -> None:
    with pytest.raises(ValueError, match="not one string"):
        new_hub(facade_peers="10.0.0.5")


def test_check_serve_names_an_empty_key_as_not_set() -> None:
    with pytest.raises(ValueError, match="LITEAICLI_FACADE_KEY is not set"):
        hub_app.check_serve("127.0.0.1", 8760, "")
    assert hub_app.check_serve("::1", 1, KEY) == KEY


def test_an_empty_facade_key_and_a_bad_ping_or_head_timeout_are_refused() -> None:
    with pytest.raises(ValueError, match="facade_key"):
        Hub(InMemoryTokenStore(), "")
    with pytest.raises(ValueError, match="ping_s"):
        Hub(InMemoryTokenStore(), KEY, ping_s=0)
    with pytest.raises(ValueError, match="head_timeout_s"):
        Hub(InMemoryTokenStore(), KEY, head_timeout_s=0)


@pytest.mark.parametrize(
    "auth",
    [
        None,
        b"Bearer wrong",
        b"Bearer " + KEY[:-1].encode(),
        b"Bearer " + KEY.encode() + b"x",
        b"Basic " + KEY.encode(),
        KEY.encode(),
        b"Bearer  " + KEY.encode(),
    ],
)
async def test_a_missing_or_wrong_facade_key_is_401_and_reads_no_body(auth: bytes | None) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        await call(hub, scope(auth=auth), raw)
        assert (raw.status(), raw.json()) == (401, err("a valid facade key is required"))
        assert raw.header(b"www-authenticate") == [b"Bearer"]
        assert (raw.reads, fakes["alice"].sock.requests()) == (0, [])


async def test_two_authorization_headers_are_401_even_when_one_is_right() -> None:
    hub = new_hub()
    raw = Raw([body()])
    good = (b"authorization", b"Bearer " + KEY.encode())
    await call(hub, scope(headers=[good]), raw)
    assert raw.status() == 401


async def test_the_scheme_is_case_insensitive() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO):
        raw = Raw()
        await call(
            hub, scope(method="GET", route="/v1/models", auth=b"bearer " + KEY.encode()), raw
        )
        assert raw.status() == 200


@pytest.mark.parametrize("content_type", [None, b"text/plain", b"application/jsonx"])
async def test_a_chat_body_that_is_not_json_typed_is_415(content_type: bytes | None) -> None:
    hub = new_hub()
    raw = Raw([body()])
    await call(hub, scope(content_type=content_type), raw)
    assert (raw.status(), raw.json()) == (415, err("the request body must be application/json"))
    assert raw.reads == 0


async def test_json_with_a_charset_is_accepted() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, req, _ = await exchange(
            hub,
            fakes["alice"],
            Head("x", 200, ()),
            End("x"),
            sc=scope(content_type=b"application/json; charset=utf-8"),
        )
        assert raw.status() == 200
        assert req.headers == (("content-type", "application/json"),)


async def test_a_declared_length_over_8_mib_is_413_unread() -> None:
    hub = new_hub()
    raw = Raw([body()])
    length = (b"content-length", str(MAX_BODY_BYTES + 1).encode())
    await call(hub, scope(headers=[length]), raw)
    assert (raw.status(), raw.json()) == (413, err("the request body is larger than 8 MiB"))
    assert raw.reads == 0


async def test_a_streamed_body_over_8_mib_is_413_as_it_arrives() -> None:
    hub = new_hub()
    raw = Raw([b"x" * MAX_BODY_BYTES, b"x", b"never read"])
    await call(hub, scope(), raw)
    assert raw.status() == 413
    assert raw.reads == 2


@pytest.mark.parametrize("value", [b"abc", b"-1"])
async def test_a_bad_content_length_is_400(value: bytes) -> None:
    hub = new_hub()
    raw = Raw([body()])
    await call(hub, scope(headers=[(b"content-length", value)]), raw)
    assert (raw.status(), raw.json()) == (400, err("the Content-Length header is not a number"))


async def test_a_body_that_does_not_arrive_in_time_is_408(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(facade, "BODY_TIMEOUT_S", 0.05)
    hub = new_hub()
    raw = Raw([b'{"model":', b"never"])

    async def slow() -> MutableMapping[str, Any]:
        if raw.reads == 1:
            await asyncio.sleep(10)
        return await Raw.receive(raw)

    await hub.asgi()(scope(), slow, raw.send)
    assert (raw.status(), raw.json()) == (408, err("the request body did not arrive in time"))


async def test_a_body_of_exactly_8_mib_reaches_the_connector_unchanged() -> None:
    hub = new_hub()
    head = b'{"model":"m1","x":"'
    payload = head + b"a" * (MAX_BODY_BYTES - len(head) - 2) + b'"}'
    assert len(payload) == MAX_BODY_BYTES
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, req, _ = await exchange(
            hub, fakes["alice"], Head("x", 200, ()), End("x"), payload=payload
        )
        assert raw.status() == 200
        assert req.body.encode() == payload


async def test_a_body_that_escaping_makes_too_large_for_a_frame_is_413() -> None:
    hub = new_hub()
    payload = b'{"model":"m1","x":"' + b"\\\\" * (MAX_FRAME // 4 + 1000) + b'"}'
    assert len(payload) <= MAX_BODY_BYTES
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([payload])
        await call(hub, scope(), raw)
        assert (raw.status(), raw.json()) == (413, err("the request body is too large to forward"))
        assert fakes["alice"].sock.requests() == []


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"not json", "the request body is not valid JSON"),
        (b"\xff\xfe", "the request body is not valid JSON"),
        (b'["model"]', "the request body must be a JSON object"),
        (
            b'{"model":"m1","model":"m2"}',
            "the request body repeats a top-level key or varies one in case",
        ),
        (
            b'{"model":"m2","Model":"m1"}',
            "the request body repeats a top-level key or varies one in case",
        ),
        (
            b'{"model":"m1","MODEL":"m1"}',
            "the request body repeats a top-level key or varies one in case",
        ),
        (
            b'{"model":"m1","x":1,"x":2}',
            "the request body repeats a top-level key or varies one in case",
        ),
        (
            b'{"model":"m1","Stream":true}',
            "the request body repeats a top-level key or varies one in case",
        ),
        (
            b'{"model":"m1","response_format":{"type":"text","type":"json_object"}}',
            "the request body repeats a key or varies one in case",
        ),
        (
            b'{"model":"m1","response_format":{"Type":"json_object"}}',
            "the request body repeats a key or varies one in case",
        ),
        (b'{"model":"m1","temperature":NaN}', "the request body is not valid JSON"),
        (b'{"model":"m1","temperature":Infinity}', "the request body is not valid JSON"),
        (b'{"model":"m1","temperature":-Infinity}', "the request body is not valid JSON"),
        (b'{"model":"m1","temperature":1e999}', "the request body is not valid JSON"),
        (b'{"model":1}', "the request body must name a model as a string"),
        (b'{"messages":[]}', "the request body must name a model as a string"),
    ],
)
async def test_a_body_the_hub_and_the_connector_could_read_differently_is_400(
    payload: bytes, message: str
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([payload])
        await call(hub, scope(), raw)
        assert (raw.status(), raw.json()) == (400, err(message))
        assert fakes["alice"].sock.requests() == []


# ---- choosing the upstream, checking the request ------------------------------------------------


async def test_the_upstream_header_names_the_upstream_and_is_not_forwarded() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        sc = scope(headers=[(b"x-liteaicli-upstream", b"ollama")])
        raw, req, _ = await exchange(
            hub, fakes["alice"], Head("x", 200, ()), End("x"), sc=sc, payload=body(model="shared")
        )
        assert (req.upstream, req.method, req.path) == ("ollama", "POST", CHAT)
        assert req.headers == (("content-type", "application/json"),)
        assert raw.header(b"x-liteaicli-upstream") == [b"ollama"]


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (b"nope", "the connector has no upstream of that name"),
        (b"Claude", "the X-LiteAICLI-Upstream header is not an upstream name"),
        (b"a" * 64, "the X-LiteAICLI-Upstream header is not an upstream name"),
        (b"cl aude", "the X-LiteAICLI-Upstream header is not an upstream name"),
    ],
)
async def test_an_unknown_or_malformed_upstream_header_is_400_unechoed(
    value: bytes, message: str
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        await call(hub, scope(headers=[(b"x-liteaicli-upstream", value)]), raw)
        assert (raw.status(), raw.json()) == (400, err(message))
        assert value not in raw.body()
        assert fakes["alice"].sock.requests() == []


async def test_a_repeated_upstream_header_is_400() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO):
        raw = Raw([body()])
        hs = [(b"x-liteaicli-upstream", b"claude"), (b"x-liteaicli-upstream", b"ollama")]
        await call(hub, scope(headers=hs), raw)
        assert (raw.status(), raw.json()) == (
            400,
            err("the X-LiteAICLI-Upstream header is repeated"),
        )


async def test_a_model_outside_the_named_upstream_is_400_model_not_allowed() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body(model="m1")])
        await call(hub, scope(headers=[(b"x-liteaicli-upstream", b"ollama")]), raw)
        assert (raw.status(), raw.json()) == (
            400,
            err(
                "the requested model is not in that upstream's model list",
                "liteaicli_model_not_allowed",
            ),
        )
        assert fakes["alice"].sock.requests() == []


async def test_without_the_header_the_one_upstream_listing_the_model_serves_it() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, req, _ = await exchange(
            hub, fakes["alice"], Head("x", 200, ()), End("x"), payload=body(model="m2")
        )
        assert req.upstream is None  # the connector's layer routes by model
        assert raw.header(b"x-liteaicli-upstream") == [b"ollama"]


@pytest.mark.parametrize(
    ("model", "message", "type_"),
    [
        (
            "gpt-x",
            "no upstream of the connector lists the requested model",
            "liteaicli_model_not_allowed",
        ),
        (
            "shared",
            "several upstreams list the requested model: name one with X-LiteAICLI-Upstream",
            "invalid_request_error",
        ),
    ],
)
async def test_no_upstream_or_several_for_the_model_is_400(
    model: str, message: str, type_: str
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body(model=model)])
        await call(hub, scope(), raw)
        assert (raw.status(), raw.json()) == (400, err(message, type_))
        assert b"gpt-x" not in raw.body()
        assert fakes["alice"].sock.requests() == []


@pytest.mark.parametrize(
    ("fields", "feature"),
    [
        ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
        ({"response_format": {"type": "json_schema", "json_schema": {}}}, "structured"),
        ({"response_format": {"type": "json_object"}}, "structured"),
        ({"stream": True}, "stream"),
    ],
)
async def test_a_feature_the_upstream_lacks_is_400_naming_it_and_nothing_is_sent(
    fields: dict[str, Any], feature: str
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body(model="m2", **fields)])
        await call(hub, scope(), raw)
        assert (raw.status(), raw.json()) == (
            400,
            err(f"the upstream does not support `{feature}`", "liteaicli_unsupported_feature"),
        )
        assert fakes["alice"].sock.requests() == []


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        ("m1", {"tools": [{"type": "function"}], "stream": True}),
        ("m1", {"response_format": {"type": "json_schema"}}),
        ("m2", {"tools": [], "stream": False, "response_format": {"type": "text"}}),
    ],
)
async def test_a_request_within_the_features_is_sent_with_its_body_unchanged(
    model: str, fields: dict[str, Any]
) -> None:
    hub = new_hub()
    payload = body(model=model, **fields)
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        sc = scope(
            headers=[
                (b"x-api-key", b"secret"),
                (b"accept", b"text/event-stream"),
                (b"cookie", b"c=1"),
                (b"user-agent", b"host"),
                (b"x-llmgw-profile", b"api"),
            ]
        )
        raw, req, _ = await exchange(
            hub, fakes["alice"], Head("x", 200, ()), End("x"), sc=sc, payload=payload
        )
        assert raw.status() == 200
        assert req.body.encode() == payload
        assert req.headers == (("content-type", "application/json"),)


# ---- the reply ----------------------------------------------------------------------------------


async def test_a_reply_passes_through_with_filtered_headers_and_the_added_ones() -> None:
    hub = new_hub()
    head = Head(
        "x",
        201,
        (
            ("content-type", "text/event-stream"),
            ("retry-after", "3"),
            ("x-llmgw-route", "r1"),
            ("x-liteaicli-ignored-params", "temperature"),
            ("set-cookie", "a=1"),
            ("server", "evil"),
            ("x-liteaicli-account", "bob"),
            ("x-liteaicli-connector", "forged"),
            ("access-control-allow-origin", "*"),
        ),
    )
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, _, task = await exchange(
            hub,
            fakes["alice"],
            head,
            Chunk("x", "data: 1\n\n"),
            Chunk("x", "data: é\n\n"),
            End("x"),
        )
        assert task.done() and task.exception() is None
        assert raw.status() == 201
        assert raw.headers() == [
            (b"content-type", b"text/event-stream"),
            (b"retry-after", b"3"),
            (b"x-llmgw-route", b"r1"),
            (b"x-liteaicli-ignored-params", b"temperature"),
            (b"x-liteaicli-account", b"alice"),
            (b"x-liteaicli-upstream", b"claude"),
            (b"x-liteaicli-connector", b"1.0.0-alice"),
        ]
        assert [m.get("body") for m in raw.sent[1:]] == [
            b"data: 1\n\n",
            "data: é\n\n".encode(),
            b"",
        ]
        assert raw.ended()


async def test_an_upstream_error_status_is_a_normal_head_passed_through() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, _, _ = await exchange(
            hub,
            fakes["alice"],
            Head("x", 429, (("content-type", "application/json"),)),
            Chunk("x", '{"error":"upstream quota"}'),
            End("x"),
        )
        assert (raw.status(), raw.body(), raw.ended()) == (429, b'{"error":"upstream quota"}', True)


async def test_models_is_the_openai_list_of_the_live_connector_hello() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO, bob=BOB_HELLO) as fakes:
        raw = Raw()
        await call(hub, scope("alice", method="GET", route="/v1/models"), raw)
        assert raw.status() == 200
        assert raw.json() == {
            "object": "list",
            "data": [
                {"id": "m1", "object": "model", "owned_by": "claude"},
                {"id": "shared", "object": "model", "owned_by": "claude"},
                {"id": "m2", "object": "model", "owned_by": "ollama"},
                {"id": "shared", "object": "model", "owned_by": "ollama"},
            ],
        }
        raw = Raw()
        await call(hub, scope("bob", method="GET", route="/v1/models"), raw)
        assert [m["id"] for m in raw.json()["data"]] == ["m1", "b1"]
        assert fakes["alice"].sock.sent == fakes["bob"].sock.sent == []  # never reaches them


async def test_the_hub_mounted_under_a_prefix_serves_the_same_paths() -> None:
    hub = new_hub()
    outer = Starlette(routes=[Mount("/aicli", app=hub.asgi())])
    async with connectors(hub, alice=ALICE_HELLO):
        raw = Raw()
        await outer(scope(method="GET", route="/v1/models", prefix="/aicli"), raw.receive, raw.send)
        assert raw.status() == 200
        raw = Raw()
        await outer(scope(method="GET", route="/v1/other", prefix="/aicli"), raw.receive, raw.send)
        assert (raw.status(), raw.json()) == (404, err("not found"))


async def test_other_methods_and_paths_have_the_openai_error_shape() -> None:
    hub = new_hub()
    raw = Raw()
    await call(hub, scope(method="GET", route=CHAT), raw)
    assert (raw.status(), raw.json()) == (405, err("method not allowed"))
    raw = Raw()
    await call(hub, scope(route="/v1/chat/completions/"), raw)
    assert (raw.status(), raw.json()) == (404, err("not found"))


# ---- design §6.3, row by row --------------------------------------------------------------------


async def test_row_no_live_connector_for_the_account_is_503_connector_offline() -> None:
    hub = new_hub()
    async with connectors(hub, bob=BOB_HELLO) as fakes:  # alice is offline, bob is live
        for route, method in [(CHAT, "POST"), ("/v1/models", "GET")]:
            raw = Raw([body()])
            await call(hub, scope("alice", method=method, route=route), raw)
            assert (raw.status(), raw.json()) == (
                503,
                err("no connector is online for this account", "liteaicli_connector_offline"),
            )
        assert fakes["bob"].sock.sent == []  # alice's path never reaches bob's connector


async def test_row_connector_dropped_before_the_head_is_502_connector_lost() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        await fakes["alice"].request()
        fakes["alice"].sock.incoming.put_nowait(None)  # the socket went away
        await asyncio.wait_for(task, 3)
        assert (raw.status(), raw.json()) == (
            502,
            err("the connector went away", "liteaicli_connector_lost"),
        )


async def test_row_connector_dropped_mid_reply_cuts_the_stream_without_the_final_chunk() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        req = await fakes["alice"].request()
        fakes["alice"].sock.push(Head(req.id, 200, SSE), Chunk(req.id, "data: 1\n\n"))
        await until(lambda: len(raw.sent) == 2)
        fakes["alice"].sock.incoming.put_nowait(None)
        with pytest.raises(ReplyCut):
            await asyncio.wait_for(task, 3)
        assert (raw.status(), raw.body(), raw.ended()) == (200, b"data: 1\n\n", False)


@pytest.mark.parametrize("code", ["upstream_lost", "over_limit", "unsupported_body", "protocol"])
async def test_row_any_error_after_the_head_cuts_the_stream_and_logs_its_code(
    code: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, _, task = await exchange(
            hub,
            fakes["alice"],
            Head("x", 200, SSE),
            Chunk("x", "data: 1\n\n"),
            injected(code, 502, f"liteaicli_{code}"),
        )
        assert isinstance(task.exception(), ReplyCut)
        assert (raw.body(), raw.ended()) == (b"data: 1\n\n", False)
    assert f"a reply was cut after its head ({code})" in caplog.text
    assert INJECTED not in caplog.text


async def test_row_a_host_that_reads_too_slowly_is_cut_with_a_cancel() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        sock = fakes["alice"].sock
        raw = Raw([body()], stall_after=1)  # the host takes one chunk, then stops reading
        task = start(hub, scope(), raw)
        req = await fakes["alice"].request()
        sock.push(Head(req.id, 200, SSE), Chunk(req.id, "first"))
        await until(lambda: len(raw.sent) == 2)  # the head and the one chunk the host took
        piece = "x" * MAX_CHUNK
        sock.push(Chunk(req.id, piece))
        await asyncio.wait_for(raw.stalled.wait(), 3)  # the hub is stuck sending it to the host
        for _ in range(QUEUE_BYTES // MAX_CHUNK + 3):
            sock.push(Chunk(req.id, piece))
        with pytest.raises(ReplyCut):
            await asyncio.wait_for(task, 3)
        assert (raw.status(), raw.body(), raw.ended()) == (200, b"first", False)
        assert sock.cancels() == [req.id]


@pytest.mark.parametrize(
    ("code", "status", "type_", "message", "retry_after"),
    [
        ("busy", 429, "liteaicli_busy", "the upstream is busy; retry shortly", [b"1"]),
        ("over_limit", 429, "liteaicli_over_limit", "a daily limit of this account is reached", []),
        (
            "upstream_unreachable",
            502,
            "liteaicli_upstream_unreachable",
            "the connector could not reach its upstream",
            [],
        ),
        (
            "not_allowed",
            502,
            "liteaicli_not_allowed",
            "the connector does not allow this request",
            [],
        ),
        (
            "upstream_unknown",
            502,
            "liteaicli_upstream_unknown",
            "the connector has no such upstream",
            [],
        ),
        (
            "unsupported_body",
            502,
            "liteaicli_unsupported_body",
            "the upstream's reply is not text",
            [],
        ),
        ("protocol", 502, "liteaicli_protocol", "the connector broke the protocol", []),
    ],
    ids=[
        "row_busy_429_retry_after",
        "row_over_limit_429",
        "row_upstream_unreachable_502",
        "row_not_allowed_502",
        "row_upstream_unknown_502",
        "row_unsupported_body_502",
        "row_protocol_502",
    ],
)
async def test_row_an_error_before_the_head_has_its_status_type_and_a_fixed_message(
    code: str, status: int, type_: str, message: str, retry_after: list[bytes]
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, _, task = await exchange(hub, fakes["alice"], injected(code, status, type_))
        assert task.exception() is None
        assert (raw.status(), raw.json()) == (status, err(message, type_))
        assert raw.header(b"retry-after") == retry_after
        assert INJECTED.encode() not in raw.body()


async def test_row_a_token_revoked_since_connecting_is_503_and_closes_4401() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        fakes["alice"].valid.ok = False
        raw = Raw([body()])
        await call(hub, scope(), raw)
        assert (raw.status(), raw.json()) == (
            503,
            err("no connector is online for this account", "liteaicli_connector_offline"),
        )
        assert fakes["alice"].sock.closed_with == (4401, "the pairing token was revoked")
        assert fakes["alice"].sock.requests() == []


async def test_row_no_head_within_head_timeout_s_is_504_with_a_cancel() -> None:
    hub = new_hub(head_timeout_s=0.1)
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        await asyncio.wait_for(call(hub, scope(), raw), 3)
        assert (raw.status(), raw.json()) == (
            504,
            err("the connector sent no reply in time", "liteaicli_timeout"),
        )
        req = fakes["alice"].sock.requests()[0]
        assert fakes["alice"].sock.cancels() == [req.id]


async def test_a_chunk_before_the_head_fails_the_request_as_502_protocol() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, req, _ = await exchange(hub, fakes["alice"], Chunk("x", INJECTED))
        assert (raw.status(), raw.json()) == (
            502,
            err("the connector broke the protocol", "liteaicli_protocol"),
        )
        assert fakes["alice"].sock.cancels() == [req.id]


# The hub's own table (controller ruling, fix round 1): the frame's status and type are ignored.
HUB_TABLE = {
    "busy": (429, "liteaicli_busy", [b"1"]),
    "over_limit": (429, "liteaicli_over_limit", []),
    "upstream_unreachable": (502, "liteaicli_upstream_unreachable", []),
    "not_allowed": (502, "liteaicli_not_allowed", []),
    "upstream_unknown": (502, "liteaicli_upstream_unknown", []),
    "unsupported_body": (502, "liteaicli_unsupported_body", []),
    "protocol": (502, "liteaicli_protocol", []),
    "bad_request": (400, "liteaicli_bad_request", []),
    "model_not_allowed": (400, "liteaicli_model_not_allowed", []),
    "unsupported_feature": (400, "liteaicli_unsupported_feature", []),
    "usage_unavailable": (503, "liteaicli_usage_unavailable", []),
    "upstream_error": (502, "liteaicli_upstream_error", []),
    "upstream_lost": (502, "liteaicli_upstream_lost", []),
}


def test_the_hub_table_names_every_protocol_error_code() -> None:
    assert set(HUB_TABLE) == set(ERROR_CODES)


@pytest.mark.parametrize("code", sorted(HUB_TABLE))
async def test_an_error_before_the_head_ignores_the_frames_status_and_type(code: str) -> None:
    hub = new_hub()
    status, type_, retry_after = HUB_TABLE[code]
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        frame = Error(None, code, 418, "visit_evil_example_com", INJECTED)
        raw, _, _ = await exchange(hub, fakes["alice"], frame)
        assert (raw.status(), raw.json()["error"]["type"]) == (status, type_)
        assert raw.header(b"retry-after") == retry_after
        assert b"visit_evil" not in raw.body()
        assert INJECTED.encode() not in raw.body()


@pytest.mark.parametrize(
    ("code", "sent", "want"),
    [("not_allowed", 403, 502), ("busy", 400, 429), ("upstream_unknown", 400, 502)],
)
async def test_a_connector_status_that_disagrees_with_the_table_loses(
    code: str, sent: int, want: int
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, _, _ = await exchange(hub, fakes["alice"], injected(code, sent, f"liteaicli_{code}"))
        assert raw.status() == want


def test_an_unknown_error_code_maps_to_502_upstream_error() -> None:
    refusal = facade._refuse_for(Error("h1", "zzz_new", 400, "visit_evil_example_com", "x"))
    assert (refusal.status, refusal.type, refusal.extra) == (502, "liteaicli_upstream_error", ())
    assert refusal.message == "the upstream failed"


async def test_an_unknown_error_code_on_the_wire_is_502() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        req = await fakes["alice"].request()
        fakes["alice"].sock.incoming.put_nowait(
            json.dumps(
                {
                    "t": "error",
                    "id": req.id,
                    "code": "zzz_new",
                    "status": 400,
                    "type": "x",
                    "message": INJECTED,
                }
            )
        )
        await asyncio.wait_for(task, 3)
        assert raw.status() == 502
        assert INJECTED.encode() not in raw.body()


# ---- admission (max_concurrency per upstream) ---------------------------------------------------

ONE_SLOT = Hello("3.0.0", (UpstreamInfo("solo", "cli", ("m1",), ("stream",), 1),))


async def test_a_request_over_max_concurrency_is_429_busy_and_never_sent() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ONE_SLOT) as fakes:
        first = Raw([body()])
        task = start(hub, scope(), first)
        await fakes["alice"].request()
        second = Raw([body()])
        await call(hub, scope(), second)
        assert (second.status(), second.json()) == (
            429,
            err("the upstream is busy; retry shortly", "liteaicli_busy"),
        )
        assert second.header(b"retry-after") == [b"1"]
        assert len(fakes["alice"].sock.requests()) == 1
        first.disconnect.set()
        await asyncio.wait_for(task, 3)


async def test_slots_are_counted_per_account() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ONE_SLOT, bob=ONE_SLOT) as fakes:
        first = Raw([body()])
        task = start(hub, scope("alice"), first)
        await fakes["alice"].request()
        raw, _, _ = await exchange(hub, fakes["bob"], Head("x", 200, ()), End("x"))
        assert raw.status() == 200
        first.disconnect.set()
        await asyncio.wait_for(task, 3)


async def _finish(outcome: str, hub: Hub, fake: Fake) -> None:
    """One request on the only slot, ended by `outcome`."""
    raw = Raw([body()])
    task = start(hub, scope(fake.conn.account), raw)
    req = await fake.request()
    sock = fake.sock
    if outcome == "end":
        sock.push(Head(req.id, 200, ()), End(req.id))
    elif outcome == "error":
        sock.push(Error(req.id, "busy", 429, "liteaicli_busy", "x"))
    elif outcome == "cut":
        sock.push(Head(req.id, 200, SSE), Error(req.id, "upstream_lost", 502, "x", "x"))
    else:
        raw.disconnect.set()
    await asyncio.wait([task], timeout=3)
    assert task.done()


@pytest.mark.parametrize("outcome", ["end", "error", "cut", "disconnect"])
async def test_the_slot_is_released_when_a_request_ends_any_way(outcome: str) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ONE_SLOT) as fakes:
        await _finish(outcome, hub, fakes["alice"])
        raw, _, _ = await exchange(hub, fakes["alice"], Head("x", 200, ()), End("x"))
        assert raw.status() == 200
        assert len(fakes["alice"].sock.requests()) == 2


async def test_the_slot_is_released_after_a_head_timeout() -> None:
    hub = new_hub(head_timeout_s=0.05)
    async with connectors(hub, alice=ONE_SLOT) as fakes:
        raw = Raw([body()])
        await call(hub, scope(), raw)
        assert raw.status() == 504
        await fakes["alice"].request()  # the one that timed out
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        await fakes["alice"].request()  # admitted: a second request frame was sent
        assert not raw.sent
        raw.disconnect.set()
        await asyncio.wait_for(task, 3)


# ---- heads the host cannot be given -------------------------------------------------------------


@pytest.mark.parametrize("status", [100, 101, 103, 199])
async def test_an_informational_head_is_502_protocol_with_a_cancel(status: int) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, req, _ = await exchange(hub, fakes["alice"], Head("x", status, ()))
        assert (raw.status(), raw.json()) == (
            502,
            err("the connector broke the protocol", "liteaicli_protocol"),
        )
        assert fakes["alice"].sock.cancels() == [req.id]


@pytest.mark.parametrize("status", [204, 304])
async def test_a_bodiless_status_with_chunk_data_is_502_protocol_with_a_cancel(
    status: int,
) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, req, _ = await exchange(
            hub, fakes["alice"], Head("x", status, ()), Chunk("x", "data")
        )  # the connector is still streaming: the hub cancels it
        assert (raw.status(), raw.json()) == (
            502,
            err("the connector broke the protocol", "liteaicli_protocol"),
        )
        assert fakes["alice"].sock.cancels() == [req.id]


@pytest.mark.parametrize("status", [204, 304])
async def test_a_bodiless_status_without_data_passes_through(status: int) -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw, _, task = await exchange(
            hub, fakes["alice"], Head("x", status, ()), Chunk("x", ""), End("x")
        )
        assert task.exception() is None
        assert (raw.status(), raw.body(), raw.ended()) == (status, b"", True)
        assert raw.header(b"x-liteaicli-account") == [b"alice"]
        assert fakes["alice"].sock.cancels() == []


# ---- the host going away ------------------------------------------------------------------------


async def test_a_host_that_disconnects_before_the_head_sends_cancel() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        req = await fakes["alice"].request()
        raw.disconnect.set()
        await asyncio.wait_for(task, 3)
        assert raw.sent == []
        assert fakes["alice"].sock.cancels() == [req.id]


async def test_a_host_that_disconnects_mid_stream_sends_cancel_and_nothing_more() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        sock = fakes["alice"].sock
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        req = await fakes["alice"].request()
        sock.push(Head(req.id, 200, SSE), Chunk(req.id, "data: 1\n\n"))
        await until(lambda: len(raw.sent) == 2)
        raw.disconnect.set()
        await asyncio.wait_for(task, 3)
        assert sock.cancels() == [req.id]
        sent = len(raw.sent)
        sock.push(Chunk(req.id, "late"), End(req.id))  # dropped: the request is over
        await asyncio.sleep(0.05)
        assert len(raw.sent) == sent
        assert fakes["alice"].conn.dropped == 2


async def test_a_finished_reply_sends_no_cancel() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        await exchange(hub, fakes["alice"], Head("x", 200, ()), End("x"))
        await asyncio.sleep(0.02)
        assert fakes["alice"].sock.cancels() == []


# ---- two accounts -------------------------------------------------------------------------------


async def test_two_accounts_reach_only_their_own_connector() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO, bob=BOB_HELLO) as fakes:
        raw_a, req_a, _ = await exchange(
            hub, fakes["alice"], Head("x", 200, ()), Chunk("x", "from alice"), End("x")
        )
        raw_b, req_b, _ = await exchange(
            hub, fakes["bob"], Head("x", 200, ()), Chunk("x", "from bob"), End("x")
        )
        assert req_a.id == req_b.id  # each connection issues its own ids
        assert (raw_a.body(), raw_b.body()) == (b"from alice", b"from bob")
        assert raw_a.header(b"x-liteaicli-account") == [b"alice"]
        assert raw_b.header(b"x-liteaicli-account") == [b"bob"]
        assert raw_b.header(b"x-liteaicli-connector") == [b"2.0.0-bob"]
        assert len(fakes["alice"].sock.requests()) == len(fakes["bob"].sock.requests()) == 1


# ---- on a real server and a real connector socket -----------------------------------------------


@contextlib.asynccontextmanager
async def served(hub: Hub) -> AsyncIterator[int]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port: int = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            hub.asgi(), lifespan="off", log_config=None, log_level=None, proxy_headers=False
        )
    )
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        await until(lambda: server.started)
        yield port
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()


@pytest.mark.parametrize("ending", ["error", "lost"])
async def test_a_cut_after_the_head_is_a_broken_reply_at_a_real_client(ending: str) -> None:
    tokens = InMemoryTokenStore()
    token = tokens.add("alice", "laptop")
    hub = Hub(tokens, KEY, ping_s=PING_S)
    async with served(hub) as port:
        ws = await ws_connect(
            f"ws://127.0.0.1:{port}/connect",
            additional_headers={"Authorization": f"Bearer {token}"},
            subprotocols=[Subprotocol(SUBPROTOCOL)],
            proxy=None,
            max_size=MAX_FRAME,
        )
        await ws.send(encode(ALICE_HELLO))
        assert isinstance(decode(str(await ws.recv())), Welcome)
        await until(lambda: hub.registry.get("alice") is not None)

        go = asyncio.Event()

        async def connector() -> None:
            req = decode(str(await ws.recv()))
            assert isinstance(req, Request)
            await ws.send(encode(Head(req.id, 200, SSE)))
            await ws.send(encode(Chunk(req.id, "data: 1\n\n")))
            await go.wait()  # the host has the head: what follows can only cut the reply
            if ending == "error":
                await ws.send(encode(Error(req.id, "upstream_lost", 502, "x", INJECTED)))
            else:
                await ws.close()

        answering = asyncio.create_task(connector())
        got = b""
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            headers = {"authorization": f"Bearer {KEY}", "content-type": "application/json"}
            async with client.stream(
                "POST", "/a/alice" + CHAT, content=body(), headers=headers
            ) as r:
                assert r.status_code == 200
                assert r.headers["x-liteaicli-account"] == "alice"
                go.set()
                with pytest.raises(httpx.RemoteProtocolError):
                    async for part in r.aiter_raw():
                        got += part
        await answering
        assert got == b"data: 1\n\n"
        await ws.close()


async def test_a_whole_reply_reaches_a_real_client_through_a_real_connector_socket() -> None:
    tokens = InMemoryTokenStore()
    token = tokens.add("alice", "laptop")
    hub = Hub(tokens, KEY, ping_s=PING_S)
    async with served(hub) as port:
        ws = await ws_connect(
            f"ws://127.0.0.1:{port}/connect",
            additional_headers={"Authorization": f"Bearer {token}"},
            subprotocols=[Subprotocol(SUBPROTOCOL)],
            proxy=None,
        )
        await ws.send(encode(ALICE_HELLO))
        await ws.recv()
        await until(lambda: hub.registry.get("alice") is not None)

        async def connector() -> Request:
            req = decode(str(await ws.recv()))
            assert isinstance(req, Request)
            await ws.send(encode(Head(req.id, 200, (("content-type", "application/json"),))))
            await ws.send(encode(Chunk(req.id, '{"ok":')))
            await ws.send(encode(Chunk(req.id, "true}")))
            await ws.send(encode(End(req.id)))
            return req

        answering = asyncio.create_task(connector())
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            r = await client.post(
                "/a/alice" + CHAT,
                content=body(),
                headers={"authorization": f"Bearer {KEY}", "content-type": "application/json"},
            )
            assert (r.status_code, r.content) == (200, b'{"ok":true}')
            forwarded = await client.post(
                "/a/alice" + CHAT,
                content=body(),
                headers={
                    "authorization": f"Bearer {KEY}",
                    "content-type": "application/json",
                    "x-forwarded-for": "203.0.113.9",
                },
            )
            assert forwarded.status_code == 403
        req = await answering
        assert req.body.encode() == body()
        await ws.close()


async def test_models_after_a_revoke_from_another_store_is_503_and_closes_4401(
    tmp_path: Path,
) -> None:
    path = tmp_path / "hub-tokens.json"
    token = FileTokenStore(path).add("alice", "laptop")
    hub = Hub(FileTokenStore(path), KEY, ping_s=60)  # no ping tick within the test
    async with served(hub) as port:
        ws = await ws_connect(
            f"ws://127.0.0.1:{port}/connect",
            additional_headers={"Authorization": f"Bearer {token}"},
            subprotocols=[Subprotocol(SUBPROTOCOL)],
            proxy=None,
        )
        await ws.send(encode(ALICE_HELLO))
        await ws.recv()
        await until(lambda: hub.registry.get("alice") is not None)
        headers = {"authorization": f"Bearer {KEY}"}
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            before = await client.get("/a/alice/v1/models", headers=headers)
            assert before.status_code == 200
            other = FileTokenStore(path)
            (entry,) = other.entries()
            assert other.revoke(entry.id)
            after = await client.get("/a/alice/v1/models", headers=headers)
        assert (after.status_code, after.json()) == (
            503,
            err("no connector is online for this account", "liteaicli_connector_offline"),
        )
        with contextlib.suppress(Exception):
            while True:
                await asyncio.wait_for(ws.recv(), 3)
        assert ws.close_code == 4401


# ---- liteaicli hub serve ------------------------------------------------------------------------

runner = CliRunner()


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "localhost", "192.168.1.10", "127.0.0.2", ""])
def test_hub_serve_refuses_a_host_that_is_not_a_loopback_literal(
    host: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LITEAICLI_FACADE_KEY", KEY)
    monkeypatch.setattr(hub_app, "run", _never)
    result = runner.invoke(cli.app, ["hub", "serve", "--host", host])
    assert result.exit_code == 2
    assert "hub serve binds loopback only (127.0.0.1, ::1)" in result.output
    assert KEY not in result.output


@pytest.mark.parametrize("value", [None, ""])
def test_hub_serve_refuses_a_missing_facade_key(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if value is None:
        monkeypatch.delenv("LITEAICLI_FACADE_KEY", raising=False)
    else:
        monkeypatch.setenv("LITEAICLI_FACADE_KEY", value)
    monkeypatch.setattr(hub_app, "run", _never)
    result = runner.invoke(cli.app, ["hub", "serve"])
    assert result.exit_code == 2
    assert result.output == (
        "liteaicli: LITEAICLI_FACADE_KEY is not set: hub serve needs a facade key\n"
    )


def test_hub_serve_refuses_a_short_facade_key_without_printing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    short = "s3cr3t-" + "z" * 24  # 31 characters
    monkeypatch.setenv("LITEAICLI_FACADE_KEY", short)
    monkeypatch.setattr(hub_app, "run", _never)
    result = runner.invoke(cli.app, ["hub", "serve"])
    assert result.exit_code == 2
    assert result.output == (
        "liteaicli: LITEAICLI_FACADE_KEY is shorter than 32 characters: use a longer one\n"
    )


def _never(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("the hub must not start")


def test_hub_serve_runs_uvicorn_on_loopback_with_safe_options_and_the_default_tokens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    monkeypatch.setattr(layer, "default_state_dir", lambda: state)
    monkeypatch.setenv("LITEAICLI_FACADE_KEY", KEY)
    seen: list[uvicorn.Config] = []

    async def fake_serve(self: uvicorn.Server, sockets: Any = None) -> None:
        seen.append(self.config)

    monkeypatch.setattr(uvicorn.Server, "serve", fake_serve)
    result = runner.invoke(cli.app, ["hub", "serve", "--host", "::1", "--port", "9999"])
    assert result.exit_code == 0, result.output
    assert result.output == ""
    (config,) = seen
    assert (config.host, config.port) == ("::1", 9999)
    assert (config.proxy_headers, config.server_header) == (False, False)
    assert config.forwarded_allow_ips == []
    assert config.ws_max_size == MAX_FRAME
    assert isinstance(config.app, Starlette)
    assert cli.HUB_PORT == hub_app.DEFAULT_PORT == 8760


def test_hub_serve_uses_the_token_file_it_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LITEAICLI_FACADE_KEY", KEY)
    calls: list[tuple[Path, dict[str, Any]]] = []
    monkeypatch.setattr(hub_app, "run", lambda path, **kw: calls.append((path, kw)))
    path = tmp_path / "t.json"
    result = runner.invoke(cli.app, ["hub", "serve", "--tokens", str(path)])
    assert result.exit_code == 0, result.output
    assert calls == [(path, {"facade_key": KEY, "host": "127.0.0.1", "port": 8760})]


def test_hub_serve_defaults_to_the_token_file_hub_token_uses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    state = tmp_path / "state"
    monkeypatch.setattr(layer, "default_state_dir", lambda: state)
    monkeypatch.setenv("LITEAICLI_FACADE_KEY", KEY)
    calls: list[Path] = []
    monkeypatch.setattr(hub_app, "run", lambda path, **kw: calls.append(path))
    assert runner.invoke(cli.app, ["hub", "serve"]).exit_code == 0
    assert calls == [state / "hub-tokens.json"]


async def test_an_upstream_header_longer_than_the_protocols_names_is_400_and_never_forwarded() -> (
    None
):
    """The header follows the protocol's upstream-name rule (at most 32 characters): a longer
    name could never be in a `request` frame, so it is refused like any malformed name."""
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        for value in (b"a" * 33, b"a" * 63):
            raw = Raw([body()])
            await call(hub, scope(headers=[(b"x-liteaicli-upstream", value)]), raw)
            assert (raw.status(), raw.json()) == (
                400,
                err("the X-LiteAICLI-Upstream header is not an upstream name"),
            )
        raw, req, _ = await exchange(
            hub,
            fakes["alice"],
            Head("x", 200, ()),
            End("x"),
            sc=scope(headers=[(b"x-liteaicli-upstream", b"claude")]),
        )
        assert req.upstream == "claude" and len(fakes["alice"].sock.requests()) == 1


async def test_a_request_cancelled_on_the_hub_before_its_head_sends_the_host_nothing() -> None:
    hub = new_hub()
    async with connectors(hub, alice=ALICE_HELLO) as fakes:
        raw = Raw([body()])
        task = start(hub, scope(), raw)
        req = await fakes["alice"].request()
        await fakes["alice"].conn.cancel(req.id)
        await asyncio.wait_for(task, 3)
        assert raw.sent == []
        assert Cancel(req.id) in fakes["alice"].sock.frames()
