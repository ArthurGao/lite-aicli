"""The hub's connect endpoint and connection registry (design §4.1, §4.2, §4.5, §6.4).

Handshake refusals run on Starlette's TestClient; everything that needs two peers at once runs a
real uvicorn on a loopback port inside the test's own event loop, with a raw `websockets` client
as the connector (full control over the frames it sends) or the real connector. Timing
(deadlines, idle, ping ticks) runs on an injected clock over an in-memory socket.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import socket
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.client import connect as ws_connect
from websockets.exceptions import ConnectionClosed
from websockets.typing import Subprotocol

import lite_aicli
from lite_aicli.connector.client import run_connector
from lite_aicli.hub import connect as hub_connect
from lite_aicli.hub.connect import connect_route
from lite_aicli.hub.registry import (
    QUEUE_BYTES,
    Connection,
    HubRequestError,
    Registry,
    RequestHandle,
)
from lite_aicli.hub.tokens import FileTokenStore
from lite_aicli.protocol import (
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
    Ping,
    Pong,
    Request,
    Unknown,
    UpstreamInfo,
    Welcome,
    decode,
    encode,
)
from tests.layer_fakes import Env, Feed, body, config

pytestmark = pytest.mark.posix  # the hub and connector run on POSIX only (design §15)

PING_S = 5
PATH = "/v1/chat/completions"
JSON = (("content-type", "application/json"),)


def hello(connector: str = "0.1.0", name: str = "a") -> Hello:
    return Hello(connector, (UpstreamInfo(name, "http", ("m1",), ("stream",), 2),))


HELLO_ALICE = hello("1.0.0-alice", "alice-up")
HELLO_BOB = hello("2.0.0-bob", "bob-up")


def request(marker: str = "hi") -> Request:
    return Request("ignored", None, "POST", PATH, JSON, json.dumps({"model": "m1", "x": marker}))


# ---- fakes --------------------------------------------------------------------------------------


class FakeClock:
    """`sleep` waits until the test advances the clock past its deadline; `time` reads it."""

    def __init__(self) -> None:
        self.now = 0.0
        self._waiters: list[tuple[float, asyncio.Future[None]]] = []

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        entry = (self.now + seconds, fut)
        self._waiters.append(entry)
        try:
            await fut
        finally:
            self._waiters.remove(entry)

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for due, fut in list(self._waiters):
            if due <= self.now and not fut.done():
                fut.set_result(None)
        await spin()


async def spin(rounds: int = 30) -> None:
    for _ in range(rounds):
        await asyncio.sleep(0)


async def until(pred: Callable[[], bool], timeout: float = 3.0) -> None:
    async def wait() -> None:
        while not pred():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(wait(), timeout)


class MemSocket:
    """An in-memory server-side socket: the test pushes what the connector sends; sends are
    recorded, or hang while `stuck` (a connector that stopped reading)."""

    def __init__(self) -> None:
        self.incoming: asyncio.Queue[str | bytes | None] = asyncio.Queue()
        self.sent: list[str] = []
        self.stuck = False
        self.closed_with: tuple[int, str] | None = None

    def push(self, *frames: Frame | str | bytes | None) -> None:
        for f in frames:
            self.incoming.put_nowait(f if f is None or isinstance(f, str | bytes) else encode(f))

    def frames(self) -> list[Frame]:
        return [decode(t) for t in self.sent]  # type: ignore[misc]

    async def receive(self) -> str | bytes | None:
        return await self.incoming.get()

    async def send(self, text: str) -> None:
        if self.stuck:
            await asyncio.Event().wait()
        self.sent.append(text)

    async def close(self, code: int, reason: str) -> None:
        if self.closed_with is None:
            self.closed_with = (code, reason)


class Validity:
    def __init__(self) -> None:
        self.ok = True
        self.calls = 0

    async def __call__(self) -> bool:
        self.calls += 1
        return self.ok


def mem_connection(
    account: str, clock: FakeClock, valid: Validity | None = None
) -> tuple[Connection, MemSocket, asyncio.Task[None]]:
    sock = MemSocket()
    conn = Connection(
        sock,
        account=account,
        hello=HELLO_ALICE if account == "alice" else HELLO_BOB,
        still_valid=valid or Validity(),
        ping_s=PING_S,
        sleep=clock.sleep,
        clock=clock.time,
    )
    return conn, sock, asyncio.create_task(conn.run())


async def drain(handle: RequestHandle) -> list[Frame]:
    return [frame async for frame in handle]


# ---- the hub on a real loopback socket, in this event loop --------------------------------------


@pytest.fixture
def tokens(tmp_path: Path) -> FileTokenStore:
    return FileTokenStore(tmp_path / "hub" / "hub-tokens.json")


@contextlib.asynccontextmanager
async def hub_server(
    registry: Registry, tokens: FileTokenStore, clock: FakeClock | None = None, ws: str = "auto"
) -> AsyncIterator[int]:
    kwargs: dict[str, Any] = {"ping_s": PING_S}
    if clock is not None:
        kwargs |= {"sleep": clock.sleep, "clock": clock.time}
    app = Starlette(routes=[connect_route(registry, tokens, **kwargs)])
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port: int = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            lifespan="off",
            log_config=None,
            log_level=None,
            proxy_headers=False,
            timeout_graceful_shutdown=2,
            ws=ws,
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


async def dial(port: int, token: str, first: Hello | None = HELLO_ALICE) -> ClientConnection:
    ws = await ws_connect(
        f"ws://127.0.0.1:{port}/connect",
        additional_headers={"Authorization": f"Bearer {token}"},
        subprotocols=[Subprotocol(SUBPROTOCOL)],
        proxy=None,
        max_size=MAX_FRAME,
    )
    if first is not None:
        await ws.send(encode(first))
        assert isinstance(decode(str(await ws.recv())), Welcome)
    return ws


async def recv(ws: ClientConnection) -> Frame:
    frame = decode(str(await asyncio.wait_for(ws.recv(), 3)))
    assert not isinstance(frame, Unknown)
    return frame


async def closed_with(ws: ClientConnection) -> tuple[int | None, str | None]:
    with contextlib.suppress(ConnectionClosed):
        while True:
            await asyncio.wait_for(ws.recv(), 3)
    return ws.close_code, ws.close_reason


async def live(registry: Registry, account: str) -> Connection:
    await until(lambda: registry.get(account) is not None)
    conn = registry.get(account)
    assert conn is not None
    return conn


# ---- handshake (TestClient) ---------------------------------------------------------------------


@pytest.fixture
def app(tokens: FileTokenStore) -> tuple[Starlette, Registry]:
    registry = Registry()
    route = connect_route(registry, tokens, ping_s=PING_S, hello_timeout_s=0.3)
    return Starlette(routes=[route]), registry


def refused(
    client: TestClient, headers: Any, subprotocols: list[str] | None
) -> WebSocketDisconnect:
    with client.websocket_connect("/connect", subprotocols=subprotocols, headers=headers) as ws:
        with pytest.raises(WebSocketDisconnect) as info:
            ws.receive_text()
        assert ws.accepted_subprotocol == (
            SUBPROTOCOL if subprotocols and SUBPROTOCOL in subprotocols else None
        )
    return info.value


@pytest.mark.parametrize("subprotocols", [None, ["liteaicli.v2"], ["x", "liteaicli"]])
def test_no_common_subprotocol_is_accepted_then_closed_4426(
    app: tuple[Starlette, Registry], tokens: FileTokenStore, subprotocols: list[str] | None
) -> None:
    token = tokens.add("alice", "laptop")
    with TestClient(app[0]) as client:
        gone = refused(client, {"authorization": f"Bearer {token}"}, subprotocols)
    assert (gone.code, gone.reason) == (4426, "no common protocol version")
    assert app[1].accounts() == []


@pytest.mark.parametrize(
    "case",
    [
        "none",
        "unknown",
        "revoked",
        "basic",
        "scheme_only",
        "two_words",
        "two_headers",
        "origin",
        "lowercase_ok",
    ],
)
def test_a_bad_bearer_or_a_browser_origin_is_accepted_then_closed_4401(
    app: tuple[Starlette, Registry], tokens: FileTokenStore, case: str
) -> None:
    token = tokens.add("alice", "laptop")
    revoked = tokens.add("alice", "old")
    tokens.revoke(tokens.lookup(revoked).id)  # type: ignore[union-attr]
    unknown = "lac_" + "A" * 43
    headers = {
        "none": httpx.Headers(),
        "unknown": httpx.Headers({"authorization": f"Bearer {unknown}"}),
        "revoked": httpx.Headers({"authorization": f"Bearer {revoked}"}),
        "basic": httpx.Headers({"authorization": f"Basic {token}"}),
        "scheme_only": httpx.Headers({"authorization": "Bearer"}),
        "two_words": httpx.Headers({"authorization": f"Bearer {token} {token}"}),
        "two_headers": httpx.Headers(
            [("authorization", f"Bearer {token}"), ("authorization", f"Bearer {token}")]
        ),
        "origin": httpx.Headers(
            {"authorization": f"Bearer {token}", "origin": "https://evil.example"}
        ),
        "lowercase_ok": httpx.Headers({"authorization": f"bEaReR {token}"}),
    }[case]
    with TestClient(app[0]) as client:
        if case == "lowercase_ok":  # the scheme is case-insensitive: this one is served
            with client.websocket_connect(
                "/connect", subprotocols=[SUBPROTOCOL], headers=headers
            ) as ws:
                ws.send_text(encode(HELLO_ALICE))
                assert decode(ws.receive_text()) == Welcome("alice", lite_aicli.__version__, 5)
            return
        gone = refused(client, headers, [SUBPROTOCOL])
    assert (gone.code, gone.reason) == (4401, "the pairing token was refused")
    assert app[1].accounts() == []


def test_each_token_gets_a_welcome_naming_its_own_account_and_the_registry_keeps_both(
    app: tuple[Starlette, Registry], tokens: FileTokenStore
) -> None:
    alice, bob = tokens.add("alice", "laptop"), tokens.add("bob", "desktop")
    with TestClient(app[0]) as client:
        with (
            client.websocket_connect(
                "/connect", [SUBPROTOCOL], headers={"authorization": f"Bearer {alice}"}
            ) as wa,
            client.websocket_connect(
                "/connect", [SUBPROTOCOL], headers={"authorization": f"Bearer {bob}"}
            ) as wb,
        ):
            wa.send_text(encode(HELLO_ALICE))
            wb.send_text(encode(HELLO_BOB))
            assert decode(wa.receive_text()) == Welcome("alice", lite_aicli.__version__, PING_S)
            assert decode(wb.receive_text()) == Welcome("bob", lite_aicli.__version__, PING_S)
            wa.send_text(encode(Ping()))  # a round trip: both are attached by now
            wb.send_text(encode(Ping()))
            assert decode(wa.receive_text()) == Pong()
            assert decode(wb.receive_text()) == Pong()
            registry = app[1]
            assert registry.accounts() == ["alice", "bob"]
            assert registry.get("alice").hello == HELLO_ALICE  # type: ignore[union-attr]
            assert registry.get("bob").hello == HELLO_BOB  # type: ignore[union-attr]


def test_no_hello_in_time_is_closed_4400(
    app: tuple[Starlette, Registry], tokens: FileTokenStore
) -> None:
    token = tokens.add("alice", "laptop")
    with TestClient(app[0]) as client:
        with client.websocket_connect(
            "/connect", [SUBPROTOCOL], headers={"authorization": f"Bearer {token}"}
        ) as ws:
            with pytest.raises(WebSocketDisconnect) as info:
                ws.receive_text()
    assert (info.value.code, info.value.reason) == (4400, "no hello in time")
    assert app[1].accounts() == []


@pytest.mark.parametrize(
    ("first", "code"),
    [
        (encode(Ping()), 4400),
        ("not json", 4400),
        (b"\x00binary", 4400),
        (json.dumps({"t": "hello", "connector": "1.0", "upstreams": [], "account": "bob"}), 4400),
        ("x" * (MAX_FRAME + 1), 1009),
    ],
    ids=["ping", "garbage", "binary", "hello_naming_another_account", "over_max_frame"],
)
def test_a_first_frame_that_is_not_a_good_hello_closes(
    app: tuple[Starlette, Registry], tokens: FileTokenStore, first: str | bytes, code: int
) -> None:
    token = tokens.add("alice", "laptop")
    with TestClient(app[0]) as client:
        with client.websocket_connect(
            "/connect", [SUBPROTOCOL], headers={"authorization": f"Bearer {token}"}
        ) as ws:
            if isinstance(first, bytes):
                ws.send_bytes(first)
            else:
                ws.send_text(first)
            with pytest.raises(WebSocketDisconnect) as info:
                ws.receive_text()
    assert info.value.code == code
    assert app[1].accounts() == []


def test_a_hello_naming_its_own_account_is_welcomed(
    app: tuple[Starlette, Registry], tokens: FileTokenStore
) -> None:
    token = tokens.add("alice", "laptop")
    with TestClient(app[0]) as client:
        with client.websocket_connect(
            "/connect", [SUBPROTOCOL], headers={"authorization": f"Bearer {token}"}
        ) as ws:
            ws.send_text(json.dumps({**json.loads(encode(HELLO_ALICE)), "account": "alice"}))
            assert decode(ws.receive_text()) == Welcome("alice", lite_aicli.__version__, PING_S)


# ---- routing, two accounts, replace, revoke (real uvicorn) --------------------------------------


async def test_two_accounts_with_the_same_request_ids_never_cross_and_stray_ids_are_dropped(
    tokens: FileTokenStore,
) -> None:
    registry = Registry()
    async with hub_server(registry, tokens) as port:
        wa = await dial(port, tokens.add("alice", "laptop"), HELLO_ALICE)
        wb = await dial(port, tokens.add("bob", "desktop"), HELLO_BOB)
        ca, cb = await live(registry, "alice"), await live(registry, "bob")
        assert (ca.hello, cb.hello) == (HELLO_ALICE, HELLO_BOB)
        ha = await ca.request(request("for-alice"))
        hb = await cb.request(request("for-bob"))
        ra, rb = await recv(wa), await recv(wb)
        assert ha.id == hb.id == "h1"  # each connection issues its own ids
        assert ra == replace(request("for-alice"), id="h1")
        assert rb == replace(request("for-bob"), id="h1")
        # bob's connector answers an id bob's connection never issued, and a finished one later
        await wb.send(encode(Head("h2", 200, JSON)))
        await wb.send(encode(Head("h1", 200, JSON)))
        await wb.send(encode(Chunk("h1", "bob-reply")))
        await wb.send(encode(End("h1")))
        await wa.send(encode(Head("h1", 201, JSON)))
        await wa.send(encode(Chunk("h1", "alice-reply")))
        await wa.send(encode(End("h1")))
        assert await drain(hb) == [Head("h1", 200, JSON), Chunk("h1", "bob-reply"), End("h1")]
        assert await drain(ha) == [Head("h1", 201, JSON), Chunk("h1", "alice-reply"), End("h1")]
        await wb.send(encode(Chunk("h1", "late")))
        await wb.send(encode(Ping()))
        assert await recv(wb) == Pong()
        assert (ca.dropped, cb.dropped) == (0, 2)
        assert ca.in_flight == cb.in_flight == 0
        await wa.close()
        await wb.close()


async def test_a_second_connection_replaces_the_first_with_4001_and_fails_its_requests(
    tokens: FileTokenStore,
) -> None:
    registry = Registry()
    async with hub_server(registry, tokens) as port:
        first = await dial(port, tokens.add("alice", "laptop"), HELLO_ALICE)
        wb = await dial(port, tokens.add("bob", "desktop"), HELLO_BOB)
        old, cb = await live(registry, "alice"), await live(registry, "bob")
        stuck = await old.request(request())
        hb = await cb.request(request())
        await recv(first)
        await recv(wb)
        await first.send(encode(Head(stuck.id, 200, JSON)))
        assert await stuck.next() == Head(stuck.id, 200, JSON)
        newer_hello = hello("1.1.0-alice-desktop", "alice-up")
        second = await dial(port, tokens.add("alice", "desktop"), newer_hello)
        assert await closed_with(first) == (
            4001,
            "replaced by a newer connection for this account",
        )
        with pytest.raises(HubRequestError) as info:
            await stuck.next()
        assert info.value.code == "connector_lost"
        await until(lambda: registry.get("alice") is not old)
        assert registry.get("alice").hello == newer_hello  # type: ignore[union-attr]
        assert old.close_code == 4001
        # bob's connection is untouched
        await wb.send(encode(Head(hb.id, 200, JSON)))
        await wb.send(encode(End(hb.id)))
        assert await drain(hb) == [Head(hb.id, 200, JSON), End(hb.id)]
        assert registry.accounts() == ["alice", "bob"]
        await second.close()
        await wb.close()


async def test_a_revoke_from_another_store_closes_4401_within_one_ping_tick(
    tokens: FileTokenStore,
) -> None:
    clock = FakeClock()
    registry = Registry()
    async with hub_server(registry, tokens, clock) as port:
        alice_token = tokens.add("alice", "laptop")
        wa = await dial(port, alice_token, HELLO_ALICE)
        wb = await dial(port, tokens.add("bob", "desktop"), HELLO_BOB)
        ca, cb = await live(registry, "alice"), await live(registry, "bob")
        in_flight = await ca.request(request())
        await recv(wa)
        other_process = FileTokenStore(tokens.path)
        assert other_process.revoke(other_process.lookup(alice_token).id)  # type: ignore[union-attr]
        await wa.send(encode(Ping()))  # still open until the tick
        assert await recv(wa) == Pong()
        await wb.send(encode(Ping()))
        assert await recv(wb) == Pong()
        await clock.advance(PING_S)
        assert await closed_with(wa) == (4401, "the pairing token was revoked")
        with pytest.raises(HubRequestError) as info:
            await in_flight.next()
        assert info.value.code == "connector_lost"
        assert registry.get("alice") is None
        assert registry.accounts() == ["bob"]
        assert registry.get("bob") is cb and not cb.closed
        await wb.close()


async def test_a_slow_consumer_is_cut_alone_while_another_request_completes_and_pings_go_on(
    tokens: FileTokenStore,
) -> None:
    registry = Registry()
    async with hub_server(registry, tokens) as port:
        wa = await dial(port, tokens.add("alice", "laptop"), HELLO_ALICE)
        wb = await dial(port, tokens.add("bob", "desktop"), HELLO_BOB)
        ca, cb = await live(registry, "alice"), await live(registry, "bob")
        slow = await ca.request(request("slow"))
        quick = await ca.request(request("quick"))
        hb = await cb.request(request("bob"))
        sent = [await recv(wa) for _ in range(2)]
        assert [f.id for f in sent if isinstance(f, Request)] == [slow.id, quick.id]
        await recv(wb)
        piece = "x" * MAX_CHUNK
        fits = QUEUE_BYTES // MAX_CHUNK
        await wa.send(encode(Head(slow.id, 200, JSON)))
        for _ in range(fits + 1):  # one chunk over the buffer
            await wa.send(encode(Chunk(slow.id, piece)))
        await wa.send(encode(Chunk(slow.id, piece)))  # after the cut: dropped
        await wa.send(encode(Ping()))
        await wa.send(encode(Head(quick.id, 200, JSON)))
        await wa.send(encode(Chunk(quick.id, "fast")))
        await wa.send(encode(End(quick.id)))
        assert {await recv(wa), await recv(wa)} == {Cancel(slow.id), Pong()}
        assert await drain(quick) == [
            Head(quick.id, 200, JSON),
            Chunk(quick.id, "fast"),
            End(quick.id),
        ]
        with pytest.raises(HubRequestError) as info:
            await slow.next()
        assert info.value.code == "slow_consumer"
        assert slow.buffered == 0
        assert ca.dropped == 1 and not ca.closed
        await wb.send(encode(Head(hb.id, 200, JSON)))
        await wb.send(encode(End(hb.id)))
        assert await drain(hb) == [Head(hb.id, 200, JSON), End(hb.id)]
        await wa.close()
        await wb.close()


async def test_a_chunk_of_a_full_buffer_is_kept_exactly_at_the_limit(
    tokens: FileTokenStore,
) -> None:
    registry = Registry()
    async with hub_server(registry, tokens) as port:
        wa = await dial(port, tokens.add("alice", "laptop"), HELLO_ALICE)
        ca = await live(registry, "alice")
        handle = await ca.request(request())
        await recv(wa)
        await wa.send(encode(Head(handle.id, 200, JSON)))
        for _ in range(QUEUE_BYTES // MAX_CHUNK):
            await wa.send(encode(Chunk(handle.id, "y" * MAX_CHUNK)))
        await wa.send(encode(Ping()))
        assert await recv(wa) == Pong()
        assert handle.buffered == QUEUE_BYTES
        await wa.send(encode(End(handle.id)))
        frames = await drain(handle)
        assert len(frames) == 2 + QUEUE_BYTES // MAX_CHUNK
        assert frames[-1] == End(handle.id)
        await wa.close()


@pytest.mark.parametrize(
    ("frame", "code"),
    [
        (b"binary", 4400),
        ("not json", 4400),
        (encode(Request("c1", None, "POST", PATH, (), "{}")), 4400),
        (encode(HELLO_ALICE), 4400),
        ("x" * (MAX_FRAME + 1), 1009),
    ],
    ids=["binary", "garbage", "request_from_connector", "second_hello", "over_max_frame"],
)
async def test_a_frame_that_breaks_the_protocol_without_a_request_closes_the_socket(
    tokens: FileTokenStore, frame: str | bytes, code: int
) -> None:
    registry = Registry()
    async with hub_server(registry, tokens) as port:
        wa = await dial(port, tokens.add("alice", "laptop"), HELLO_ALICE)
        wb = await dial(port, tokens.add("bob", "desktop"), HELLO_BOB)
        ca = await live(registry, "alice")
        handle = await ca.request(request())
        await recv(wa)
        await wa.send(frame)
        assert (await closed_with(wa))[0] == code
        with pytest.raises(HubRequestError) as info:
            await handle.next()
        assert info.value.code == "connector_lost"
        await wb.send(encode(Ping()))
        assert await recv(wb) == Pong()
        await wb.close()


async def test_a_broken_or_out_of_order_frame_for_a_request_cuts_that_request_only(
    tokens: FileTokenStore,
) -> None:
    registry = Registry()
    async with hub_server(registry, tokens) as port:
        wa = await dial(port, tokens.add("alice", "laptop"), HELLO_ALICE)
        ca = await live(registry, "alice")
        early, broken, twice, fine = [await ca.request(request()) for _ in range(4)]
        for _ in range(4):
            await recv(wa)
        await wa.send(encode(Chunk(early.id, "before any head")))
        await wa.send(json.dumps({"t": "head", "id": broken.id, "status": "two hundred"}))
        await wa.send(encode(Head(twice.id, 200, JSON)))
        await wa.send(encode(Head(twice.id, 200, JSON)))
        await wa.send(json.dumps({"t": "future_frame", "id": fine.id}))  # dropped (§4.4)
        await wa.send(encode(Head(fine.id, 200, JSON)))
        await wa.send(encode(Error(fine.id, "upstream_lost", 502, "x", "gone")))
        assert {await recv(wa) for _ in range(3)} == {
            Cancel(early.id),
            Cancel(broken.id),
            Cancel(twice.id),
        }
        for cut in (early, broken, twice):
            with pytest.raises(HubRequestError) as info:
                await cut.next()
            assert info.value.code == "protocol"
        assert await drain(fine) == [
            Head(fine.id, 200, JSON),
            Error(fine.id, "upstream_lost", 502, "x", "gone"),
        ]
        assert not ca.closed
        await wa.close()


@pytest.mark.parametrize(
    "authorization",
    [["Bearer {alice}", "Bearer {alice}"], ["Bearer {alice}", "Bearer {bob}"]],
    ids=["same_twice", "two_tokens"],
)
async def test_two_authorization_headers_on_a_real_upgrade_are_closed_4401(
    tokens: FileTokenStore, authorization: list[str]
) -> None:
    registry = Registry()
    names = {"alice": tokens.add("alice", "laptop"), "bob": tokens.add("bob", "desktop")}
    async with hub_server(registry, tokens) as port:
        ws = await ws_connect(
            f"ws://127.0.0.1:{port}/connect",
            additional_headers=[("Authorization", v.format(**names)) for v in authorization],
            subprotocols=[Subprotocol(SUBPROTOCOL)],
            proxy=None,
        )
        assert ws.subprotocol == SUBPROTOCOL
        assert await closed_with(ws) == (4401, "the pairing token was refused")
    assert registry.accounts() == []


# ---- deadlines, idle and the token re-check (in-memory socket, injected clock) ------------------


async def test_a_connector_that_stops_reading_is_closed_1011_and_stalls_no_other_account() -> None:
    clock = FakeClock()
    ca, sa, ta = mem_connection("alice", clock)
    cb, sb, tb = mem_connection("bob", clock)
    first = await ca.request(request())
    sa.stuck = True
    blocked = asyncio.create_task(ca.request(request()))
    await spin()
    hb = await cb.request(request())  # bob is not held up by alice's stuck send
    assert [f.id for f in sb.frames()] == [hb.id]  # type: ignore[union-attr]
    await clock.advance(3 * PING_S - 1)
    assert not blocked.done() and not ca.closed
    await clock.advance(1)
    with pytest.raises(HubRequestError) as info:
        await blocked
    assert info.value.code == "connector_lost"
    with pytest.raises(HubRequestError) as info:
        await first.next()
    assert info.value.code == "connector_lost"
    await asyncio.wait_for(ta, 2)
    assert sa.closed_with == (1011, f"a send to the connector took over {3 * PING_S} s")
    assert not cb.closed and sb.closed_with is None
    sb.push(Head(hb.id, 200, JSON), End(hb.id))
    assert await drain(hb) == [Head(hb.id, 200, JSON), End(hb.id)]
    sb.push(None)
    await asyncio.wait_for(tb, 2)


async def test_nothing_from_the_connector_for_three_ping_intervals_closes_1011() -> None:
    clock = FakeClock()
    _, sa, ta = mem_connection("alice", clock)
    cb, sb, tb = mem_connection("bob", clock)
    await clock.advance(2 * PING_S)
    sb.push(Ping())  # bob's frame resets bob's idle clock only
    await spin()
    await clock.advance(PING_S)
    await asyncio.wait_for(ta, 2)
    assert sa.closed_with == (1011, f"no frame from the connector for {3 * PING_S} s")
    assert not cb.closed
    await clock.advance(PING_S)
    assert not cb.closed
    await clock.advance(PING_S)
    await asyncio.wait_for(tb, 2)
    assert sb.closed_with == (1011, f"no frame from the connector for {3 * PING_S} s")


async def test_a_request_after_a_revoke_is_offline_closes_4401_and_sends_nothing() -> None:
    clock = FakeClock()
    valid = Validity()
    ca, sa, ta = mem_connection("alice", clock, valid)
    cb, sb, tb = mem_connection("bob", clock)
    valid.ok = False
    with pytest.raises(HubRequestError) as info:
        await ca.request(request())
    assert info.value.code == "connector_offline"
    assert sa.sent == []
    assert sa.closed_with == (4401, "the pairing token was revoked")
    hb = await cb.request(request())
    assert [f.id for f in sb.frames()] == [hb.id]  # type: ignore[union-attr]
    await asyncio.wait_for(ta, 2)
    sb.push(None)
    await asyncio.wait_for(tb, 2)


async def test_the_token_is_rechecked_on_every_ping_tick() -> None:
    clock = FakeClock()
    valid = Validity()
    _, sa, ta = mem_connection("alice", clock, valid)
    for n in range(1, 4):
        sa.push(Ping())
        await spin()
        await clock.advance(PING_S)
        assert valid.calls == n
    valid.ok = False
    sa.push(Ping())
    await spin()
    await clock.advance(PING_S)
    await asyncio.wait_for(ta, 2)
    assert sa.closed_with == (4401, "the pairing token was revoked")


async def test_a_handle_cancelled_by_the_host_sends_cancel_and_drops_later_frames() -> None:
    clock = FakeClock()
    ca, sa, ta = mem_connection("alice", clock)
    handle = await ca.request(request())
    sa.push(Head(handle.id, 200, JSON))
    await spin()
    await handle.cancel()
    assert sa.frames()[-1] == Cancel(handle.id)
    sa.push(Chunk(handle.id, "late"), End(handle.id), Ping())
    await spin()
    assert ca.dropped == 2 and ca.in_flight == 0
    with pytest.raises(HubRequestError) as info:
        await handle.next()
    assert info.value.code == "cancelled"
    sa.push(None)
    await asyncio.wait_for(ta, 2)


async def test_attach_under_another_account_is_refused() -> None:
    clock = FakeClock()
    ca, sa, ta = mem_connection("alice", clock)
    with pytest.raises(ValueError):
        await Registry().attach("bob", ca)
    sa.push(None)
    await asyncio.wait_for(ta, 2)


# ---- the real connector as the peer -------------------------------------------------------------


async def test_real_connectors_for_two_accounts_are_served_and_a_replace_stops_the_first(
    tmp_path: Path, tokens: FileTokenStore
) -> None:
    registry = Registry()
    env_a, env_b, env_a2 = (Env(tmp_path / n) for n in ("a", "b", "a2"))
    alice, bob, alice2 = (
        tokens.add("alice", "laptop"),
        tokens.add("bob", "desktop"),
        tokens.add("alice", "desktop"),
    )
    async with hub_server(registry, tokens) as port:
        cfg = replace(config(), hub=f"http://127.0.0.1:{port}/connect")
        stops = [asyncio.Event() for _ in range(3)]
        status: list[list[str]] = [[], [], []]

        def start(n: int, token: str, env: Env) -> asyncio.Task[int]:
            return asyncio.create_task(
                run_connector(
                    cfg,
                    token=token,
                    upstreams=env.layer,
                    on_status=status[n].append,
                    rng=random.Random(1),
                    stop=stops[n],
                )
            )

        ta, tb = start(0, alice, env_a), start(1, bob, env_b)
        ca, cb = await live(registry, "alice"), await live(registry, "bob")
        prompt_a = body(messages=[{"role": "user", "content": "alice asks"}]).decode()
        prompt_b = body(messages=[{"role": "user", "content": "bob asks"}]).decode()
        frame_a = Request("x", "a", "POST", PATH, JSON, prompt_a)
        frame_b = Request("x", "a", "POST", PATH, JSON, prompt_b)
        ra, rb = await ca.request(frame_a), await cb.request(frame_b)
        got_a, got_b = await drain(ra), await drain(rb)
        assert [type(f) for f in got_a] == [Head, Chunk, End]
        assert got_a[1] == Chunk(ra.id, '{"ok":true}') and got_b[1] == Chunk(rb.id, '{"ok":true}')
        assert [c[0].decode() for c in env_a.a.calls] == [prompt_a]
        assert [c[0].decode() for c in env_b.a.calls] == [prompt_b]
        # alice's open stream, then another alice connector takes over
        env_a.a.feeds.append(Feed(b"first part", end=False))
        open_a = await ca.request(frame_a)
        assert isinstance(await open_a.next(), Head)
        tc = start(2, alice2, env_a2)
        assert await asyncio.wait_for(ta, 10) == 5
        assert status[0][-1].startswith("another connector took over this account")
        with pytest.raises(HubRequestError) as info:
            async for _ in open_a:
                pass
        assert info.value.code == "connector_lost"
        c2 = await live(registry, "alice")
        assert c2 is not ca and registry.get("bob") is cb
        for stop in stops:
            stop.set()
        assert await asyncio.wait_for(tb, 10) == 0
        assert await asyncio.wait_for(tc, 10) == 0


@pytest.mark.parametrize(
    "ws_impl",
    [
        "auto",
        # uvicorn's legacy implementation warns that it is deprecated; it is still selectable
        pytest.param(
            "websockets",
            marks=[
                pytest.mark.filterwarnings("ignore::DeprecationWarning"),
                pytest.mark.filterwarnings("ignore::uvicorn.config.UvicornDeprecationWarning"),
            ],
        ),
        "websockets-sansio",
    ],
)
async def test_no_hub_log_record_at_debug_carries_the_token_or_frame_text(
    tmp_path: Path,
    tokens: FileTokenStore,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    ws_impl: str,
) -> None:
    from uvicorn.logging import TRACE_LOG_LEVEL

    for name in ("uvicorn", "uvicorn.error", "uvicorn.asgi"):
        monkeypatch.setattr(logging.getLogger(name), "propagate", True)
    # uvicorn's `trace` level, set as log_level="trace" would, but undone after the test
    for name in ("uvicorn.error", "uvicorn.asgi"):
        monkeypatch.setattr(logging.getLogger(name), "level", TRACE_LOG_LEVEL)
    caplog.set_level(TRACE_LOG_LEVEL)
    registry = Registry()
    env = Env(tmp_path / "a")
    token = tokens.add("alice", "laptop")
    async with hub_server(registry, tokens, ws=ws_impl) as port:
        cfg = replace(config(), hub=f"http://127.0.0.1:{port}/connect")
        stop = asyncio.Event()
        task = asyncio.create_task(
            run_connector(
                cfg, token=token, upstreams=env.layer, on_status=lambda s: None, stop=stop
            )
        )
        conn = await live(registry, "alice")
        prompt = body(messages=[{"role": "user", "content": "PROMPT-MARKER-7"}]).decode()
        env.a.feeds.append(Feed(b'{"reply":"REPLY-MARKER-9"}'))
        frames = await drain(await conn.request(Request("x", "a", "POST", PATH, JSON, prompt)))
        assert frames[1] == Chunk("h1", '{"reply":"REPLY-MARKER-9"}')
        stop.set()
        assert await asyncio.wait_for(task, 10) == 0
    records = caplog.get_records("call")
    assert any(r.name == "uvicorn.error" for r in records)  # the server logged at all
    assert any(r.name == "uvicorn.asgi" for r in records)  # and at trace
    texts = [r.getMessage() for r in records]
    for secret in (token, "PROMPT-MARKER-7", "REPLY-MARKER-9"):
        assert [t for t in texts if secret in t] == []


def test_the_quiet_filter_is_installed_once() -> None:
    hub_connect.quiet_server_loggers()
    hub_connect.quiet_server_loggers()
    filters = logging.getLogger("uvicorn.error").filters
    assert sum(isinstance(f, hub_connect._NoWebsocketsDebug) for f in filters) == 1


async def test_a_sender_queued_behind_a_slow_but_progressing_write_is_not_killed() -> None:
    """The send deadline covers the socket write only, not the wait for the send lock."""
    clock = FakeClock()
    writes: list[str] = []

    class SlowSocket(MemSocket):
        async def send(self, text: str) -> None:
            await clock.sleep(2 * PING_S)  # each write takes 2/3 of the 3 x ping_s deadline
            writes.append(text)

    sock = SlowSocket()
    conn = Connection(
        sock,
        account="alice",
        hello=HELLO_ALICE,
        still_valid=Validity(),
        ping_s=PING_S,
        sleep=clock.sleep,
        clock=clock.time,
    )
    first = asyncio.create_task(conn.request(request("one")))
    second = asyncio.create_task(conn.request(request("two")))
    await spin()
    await clock.advance(2 * PING_S)  # the first write ends; the second starts
    await clock.advance(PING_S)  # 3 x ping_s since the second sender queued
    assert not conn.closed
    await clock.advance(PING_S)  # the second write ends
    await asyncio.wait_for(asyncio.gather(first, second), 3)
    assert [json.loads(decode_body(w))["x"] for w in writes] == ["one", "two"]
    assert not conn.closed


async def test_a_stuck_write_still_closes_the_socket_and_fails_the_queued_sender() -> None:
    clock = FakeClock()
    sock = MemSocket()
    sock.stuck = True
    conn = Connection(
        sock,
        account="alice",
        hello=HELLO_ALICE,
        still_valid=Validity(),
        ping_s=PING_S,
        sleep=clock.sleep,
        clock=clock.time,
    )
    first = asyncio.create_task(conn.request(request("one")))
    second = asyncio.create_task(conn.request(request("two")))
    await spin()
    await clock.advance(3 * PING_S)
    for task in (first, second):
        with pytest.raises(HubRequestError) as caught:
            await asyncio.wait_for(task, 3)
        assert caught.value.code == "connector_lost"
    assert conn.closed and conn.close_code == 1011


def decode_body(text: str) -> str:
    frame = decode(text)
    assert isinstance(frame, Request)
    return frame.body


# ---- the per-upstream slots a connection holds (admission against max_concurrency) -------------


def test_reserve_admits_up_to_the_limit_per_upstream_and_release_frees_one_once() -> None:
    conn = Connection(MemSocket(), account="alice", hello=HELLO_ALICE, still_valid=Validity())
    first = conn.reserve("a", 2)
    second = conn.reserve("a", 2)
    assert first is not None and second is not None
    assert conn.reserve("a", 2) is None
    other = conn.reserve("b", 1)  # another upstream counts on its own
    assert other is not None and conn.reserve("b", 1) is None
    first.release()
    first.release()  # a second release frees nothing more
    third = conn.reserve("a", 2)
    assert third is not None
    assert conn.reserve("a", 2) is None
    with second:
        pass
    assert conn.reserve("a", 2) is not None


# ---- the websockets DEBUG filter: which records are websockets' own ----------------------------


def test_the_websockets_filter_matches_its_package_directory_only(tmp_path: Path) -> None:
    root = tmp_path / "websockets"
    (root / "asyncio").mkdir(parents=True)
    sibling = tmp_path / "websockets_x"
    sibling.mkdir()
    quiet = hub_connect._NoWebsocketsDebug()
    quiet._root = str(root.resolve())

    def kept(pathname: Path, level: int = logging.DEBUG) -> bool:
        record = logging.LogRecord("uvicorn.error", level, str(pathname), 1, "m", None, None)
        return quiet.filter(record)

    assert kept(root / "asyncio" / "server.py") is False
    assert kept(root / "server.py") is False
    assert kept(sibling / "server.py") is True  # a name that only starts like the package
    assert kept(tmp_path / "app.py") is True
    assert kept(root / "server.py", logging.INFO) is True


def test_the_websockets_filter_decides_each_pathname_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "websockets"
    root.mkdir()
    quiet = hub_connect._NoWebsocketsDebug()
    quiet._root = str(root.resolve())
    record = logging.LogRecord(
        "uvicorn.error", logging.DEBUG, str(root / "x.py"), 1, "m", None, None
    )
    assert quiet.filter(record) is False
    resolved: list[Path] = []
    real = Path.resolve

    def counting(self: Path, strict: bool = False) -> Path:
        resolved.append(self)
        return real(self, strict)

    monkeypatch.setattr(Path, "resolve", counting)
    assert [quiet.filter(record) for _ in range(3)] == [False, False, False]
    assert resolved == []


async def test_reading_along_frees_each_chunks_bytes_so_a_long_reply_is_never_cut() -> None:
    clock = FakeClock()
    conn, sock, run = mem_connection("alice", clock)
    handle = await conn.request(request())
    piece = "é" * (MAX_CHUNK // 2)  # two UTF-8 bytes each: MAX_CHUNK bytes, half as many chars
    sock.push(Head(handle.id, 200, JSON))
    await until(lambda: handle.buffered == 0 and bool(handle._items))
    assert await handle.next() == Head(handle.id, 200, JSON)
    for _ in range(2 * QUEUE_BYTES // MAX_CHUNK):  # twice the buffer, read as it comes
        sock.push(Chunk(handle.id, piece))
        await until(lambda: handle.buffered == MAX_CHUNK)
        assert await handle.next() == Chunk(handle.id, piece)
        assert handle.buffered == 0
    sock.push(End(handle.id))
    assert await handle.next() == End(handle.id)
    assert not conn.closed
    await conn.close(1001, "test over")
    await run
