"""The connector's network lifecycle (`run_connector`) over an in-memory socket and a fake clock;
one test against a real `websockets` server on a loopback port."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.frames import Close
from websockets.typing import Subprotocol

from lite_aicli.connector.client import dial_url, read_token, run_connector, run_until_signalled
from lite_aicli.protocol import (
    MAX_FRAME,
    SUBPROTOCOL,
    Cancel,
    Chunk,
    Error,
    Frame,
    Head,
    Hello,
    Ping,
    Pong,
    Request,
    Welcome,
    decode,
    encode,
)
from lite_aicli.upstreams.config import Config
from lite_aicli.upstreams.errors import ConfigError
from tests.layer_fakes import Env, Feed, GatedFeed, body, config

TOKEN = "tok-secret-1234"
HUB = "https://hub.example/aicli/connect"
URL = "wss://hub.example/aicli/connect"
PATH = "/v1/chat/completions"
JSON = (("content-type", "application/json"),)
_WAKE = object()

pytestmark = pytest.mark.posix  # the hub and connector run on POSIX only (design §15)


# ---- fakes --------------------------------------------------------------------------------------


class FakeClock:
    """`sleep` waits until the test advances the clock past its deadline; `time` reads it."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self._waiters: list[tuple[float, asyncio.Future[None]]] = []

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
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


class FakeSocket:
    """One in-memory client connection: the hub pushes frames or a close; sends are recorded and
    can be made to block (they then raise once the socket closes)."""

    def __init__(self, *, subprotocol: str | None = SUBPROTOCOL) -> None:
        self.subprotocol = subprotocol
        self.ping_interval: float | None = None
        self.ping_timeout: float | None = None
        self.incoming: asyncio.Queue[object] = asyncio.Queue()
        self.sent: list[str] = []
        self.block: Callable[[Frame], bool] = lambda frame: False
        self.closed_with: tuple[int, str] | None = None
        self._exc: ConnectionClosed | None = None
        self._gone = asyncio.Event()
        self.changed = asyncio.Event()

    # hub side
    def push(self, *frames: Frame | str | bytes) -> None:
        for frame in frames:
            self.incoming.put_nowait(encode(frame) if not isinstance(frame, str | bytes) else frame)

    def hub_close(self, code: int, reason: str = "") -> None:
        self.incoming.put_nowait(Close(code, reason))

    def frames(self) -> list[Frame]:
        out: list[Frame] = []
        for text in self.sent:
            frame = decode(text)
            assert not hasattr(frame, "t"), frame  # never an Unknown
            out.append(frame)
        return out

    # client side (the subset of websockets' ClientConnection the connector uses)
    async def recv(self) -> str | bytes:
        if self._exc is not None:
            raise self._exc
        item = await self.incoming.get()
        if isinstance(item, Close):
            self._lost(ConnectionClosed(item, item, True))
        if self._exc is not None:
            raise self._exc
        assert isinstance(item, str | bytes)
        return item

    async def send(self, message: str) -> None:
        if self._exc is not None:
            raise self._exc
        frame = decode(message)
        if self.block(frame):  # type: ignore[arg-type]
            await self._gone.wait()
            assert self._exc is not None
            raise self._exc
        self.sent.append(message)
        self.changed.set()

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self._exc is None:
            self.closed_with = (code, reason)
            self._lost(ConnectionClosed(None, Close(code, reason), None))
            self.incoming.put_nowait(_WAKE)

    def lose(self, exc: ConnectionClosed) -> None:
        """End the socket as websockets would after closing on its own (too big, ping timeout)."""
        self._lost(exc)
        self.incoming.put_nowait(_WAKE)

    def _lost(self, exc: ConnectionClosed) -> None:
        if self._exc is None:
            self._exc = exc
        self._gone.set()
        self.changed.set()

    async def until(self, pred: Callable[[list[Frame]], bool], timeout: float = 2.0) -> None:
        async def wait() -> None:
            while not pred(self.frames()):
                self.changed.clear()
                await self.changed.wait()

        await asyncio.wait_for(wait(), timeout)


class FakeConnect:
    """Stands in for `websockets.connect`: each call takes the next scripted socket or exception
    and records the URL and options it was given."""

    def __init__(self, *script: FakeSocket | BaseException) -> None:
        self.script = list(script)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.on_call: Callable[[int], None] = lambda n: None
        self.called = asyncio.Event()

    async def __call__(self, url: str, **options: Any) -> FakeSocket:
        self.calls.append((url, options))
        self.on_call(len(self.calls))
        self.called.set()
        if not self.script:
            await asyncio.Event().wait()  # a dial that never completes
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def hub_config(hub: str | None = HUB) -> Config:
    return replace(config(), hub=hub)


class Harness:
    def __init__(self, env: Env, *script: FakeSocket | BaseException, seed: int = 7) -> None:
        self.env = env
        self.clock = FakeClock()
        self.connect = FakeConnect(*script)
        self.status: list[str] = []
        self.stop = asyncio.Event()
        self.seed = seed
        self.task: asyncio.Task[int] | None = None

    def start(self, cfg: Config | None = None) -> asyncio.Task[int]:
        self.task = asyncio.create_task(
            run_connector(
                cfg or hub_config(),
                token=TOKEN,
                upstreams=self.env.layer,
                sleep=self.clock.sleep,
                connect=self.connect,
                on_status=self.status.append,
                clock=self.clock.time,
                rng=random.Random(self.seed),
                stop=self.stop,
            )
        )
        return self.task

    async def result(self, timeout: float = 2.0) -> int:
        assert self.task is not None
        return await asyncio.wait_for(self.task, timeout)


def hello_of(env: Env) -> Hello:
    from lite_aicli.connector import Session

    async def nothing(frame: Frame) -> None:
        return None

    return Session(env.layer, nothing).hello()


def request(rid: str = "r1") -> Request:
    return Request(rid, None, "POST", PATH, (), body().decode())


async def welcomed(sock: FakeSocket, ping_s: int = 5) -> None:
    await sock.until(lambda fs: len(fs) >= 1)
    sock.push(Welcome("default", "0.1.0", ping_s))
    await spin()


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


# ---- handshake ----------------------------------------------------------------------------------


async def test_the_handshake_dials_with_the_token_header_and_subprotocol_then_hello(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("HTTPS_PROXY", "https_proxy", "WSS_PROXY", "wss_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    sock = FakeSocket()
    h = Harness(env, sock)
    h.start()
    await sock.until(lambda fs: len(fs) == 1)
    url, options = h.connect.calls[0]
    assert url == URL
    assert options == {
        "additional_headers": {"Authorization": f"Bearer {TOKEN}"},
        "subprotocols": [SUBPROTOCOL],
        "ping_interval": 20,
        "ping_timeout": 40,
        "max_size": MAX_FRAME,
        "open_timeout": 10,
        "close_timeout": 5,
        "logger": options["logger"],
        "proxy": None,  # never an environment or system proxy
    }
    assert sock.frames() == [hello_of(env)]
    sock.push(Welcome("default", "0.1.0", 7))
    await spin()
    # websockets' own keepalive follows the hub's interval once the hub has named it.
    assert (sock.ping_interval, sock.ping_timeout) == (7, 14)
    assert h.status == [f"connecting to {URL}", "connected to the hub as account default"]
    h.stop.set()
    assert await h.result() == 0
    assert sock.closed_with == (1001, "the connector is stopping")
    assert h.status[-1] == "stopped"
    assert len(h.connect.calls) == 1


@pytest.mark.parametrize(
    ("hub", "url"),
    [
        ("https://hub.example/aicli/connect", "wss://hub.example/aicli/connect"),
        ("wss://hub.example:8443/aicli/connect", "wss://hub.example:8443/aicli/connect"),
        ("http://127.0.0.1:8760/aicli/connect", "ws://127.0.0.1:8760/aicli/connect"),
        ("ws://127.0.0.2:8760/aicli/connect", "ws://127.0.0.2:8760/aicli/connect"),
        ("wss://localhost:8443/aicli/connect", "wss://localhost:8443/aicli/connect"),
        ("https://localhost/aicli/connect", "wss://localhost/aicli/connect"),
        ("http://[::1]:8760/aicli/connect", "ws://[::1]:8760/aicli/connect"),
    ],
)
def test_dial_url_maps_http_schemes_to_websocket_ones(hub: str, url: str) -> None:
    assert dial_url(hub) == url


@pytest.mark.parametrize(
    "hub", ["ws://localhost:8760/aicli/connect", "http://localhost:8760/aicli/connect"]
)
def test_a_plain_hub_must_name_a_literal_loopback_address_not_localhost(hub: str) -> None:
    with pytest.raises(ConfigError) as caught:
        dial_url(hub)
    assert str(caught.value) == (
        "hub over ws or http must name a literal loopback address, not localhost: "
        "use 127.0.0.1 or [::1]"
    )


@pytest.mark.parametrize(
    ("hub", "problem"),
    [
        (None, "hub is required by `liteaicli connect`: set it in the configuration"),
        ("ws://hub.example/aicli/connect", "hub must be https or wss unless its host is loopback"),
        ("http://10.0.0.1/aicli/connect", "hub must be https or wss unless its host is loopback"),
        ("ftp://hub.example/aicli/connect", "hub must be https or wss unless its host is loopback"),
        ("https:///aicli/connect", "hub must be https or wss unless its host is loopback"),
    ],
)
async def test_a_hub_url_that_is_missing_or_not_safe_is_refused_before_any_dial(
    env: Env, hub: str | None, problem: str
) -> None:
    # The configuration parser refuses these too; `run_connector` checks again for a Config
    # built in code.
    h = Harness(env)
    with pytest.raises(ConfigError) as caught:
        await asyncio.wait_for(h.start(hub_config(hub)), 2.0)
    assert str(caught.value) == problem
    assert h.connect.calls == []


async def test_a_token_that_cannot_go_in_a_header_is_refused_without_echoing_it(env: Env) -> None:
    for bad in ("", "has space", "tab\there", "x" * 4097, "é"):
        with pytest.raises(ConfigError) as caught:
            await asyncio.wait_for(
                run_connector(
                    hub_config(),
                    token=bad,
                    upstreams=env.layer,
                    connect=FakeConnect(),
                    on_status=lambda s: None,
                ),
                2.0,
            )
        assert str(caught.value) == "the pairing token must be 1 to 4096 visible ASCII characters"


async def test_a_hello_that_cannot_be_encoded_is_a_config_error_before_any_dial(
    tmp_path: Path,
) -> None:
    base = config()
    # Built around `parse` (which now refuses it), as a library caller could.
    cfg = replace(base, upstreams=(replace(base.upstreams[0], models=("m" * 129,)),
                                   *base.upstreams[1:]))  # fmt: skip
    env = Env(tmp_path, cfg)
    h = Harness(env, FakeSocket())
    h.start(replace(cfg, hub=HUB))
    with pytest.raises(ConfigError) as caught:
        await h.result()
    assert caught.value.key == "upstreams"
    assert str(caught.value) == (
        "the upstreams cannot be announced to the hub: "
        "each of models must be 1-128 characters without control characters"
    )
    assert h.connect.calls == []


async def test_a_hub_that_does_not_select_the_subprotocol_is_closed_4400_and_redialled(
    env: Env,
) -> None:
    first, second = FakeSocket(subprotocol=None), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await spin()
    assert first.sent == []
    assert first.closed_with == (4400, "the hub did not select the liteaicli.v1 subprotocol")
    delay = 1 * (1 + random.Random(7).uniform(-0.2, 0.2))
    assert h.clock.sleeps == [delay]
    assert h.status[-1] == (
        "connection lost (the hub did not select the liteaicli.v1 subprotocol); "
        f"reconnecting in {delay:.1f} s"
    )
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    h.stop.set()
    assert await h.result() == 0


async def test_a_first_frame_that_is_not_welcome_is_closed_4400(env: Env) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await first.until(lambda fs: len(fs) == 1)
    first.push(Ping())
    await spin()
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    assert first.closed_with == (4400, "the hub's first frame was not welcome")
    h.stop.set()
    assert await h.result() == 0


async def test_no_welcome_within_three_default_pings_is_a_drop(env: Env) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await first.until(lambda fs: len(fs) == 1)
    await spin()
    await h.clock.advance(59)
    assert first.closed_with is None
    await h.clock.advance(1)
    assert first.closed_with == (1011, "no welcome from the hub within 60 s")
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    h.stop.set()
    assert await h.result() == 0


# ---- keepalive ----------------------------------------------------------------------------------


async def test_a_hub_ping_is_answered_with_pong_and_the_connector_pings_every_ping_s(
    env: Env,
) -> None:
    sock = FakeSocket()
    h = Harness(env, sock)
    h.start()
    await welcomed(sock, ping_s=5)
    sock.push(Ping())
    await sock.until(lambda fs: fs[1:] == [Pong()])
    await h.clock.advance(4)
    assert sock.frames()[1:] == [Pong()]
    await h.clock.advance(1)
    assert sock.frames()[1:] == [Pong(), Ping()]
    sock.push(Pong())
    await spin()
    await h.clock.advance(5)
    assert sock.frames()[1:] == [Pong(), Ping(), Ping()]
    h.stop.set()
    assert await h.result() == 0


async def test_nothing_from_the_hub_for_three_ping_intervals_closes_and_redials(
    env: Env,
) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await welcomed(first, ping_s=5)
    for _ in range(2):
        await h.clock.advance(5)
    assert first.closed_with is None
    await h.clock.advance(5)  # 15 s = 3 x ping_s since the welcome
    assert first.closed_with == (1011, "no frame read from the hub for 15 s")
    assert len(h.connect.calls) == 1  # waiting out the backoff
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    assert len(h.connect.calls) == 2
    h.stop.set()
    assert await h.result() == 0


async def test_any_frame_from_the_hub_resets_the_idle_clock(env: Env) -> None:
    sock = FakeSocket()
    h = Harness(env, sock)
    h.start()
    await welcomed(sock, ping_s=5)
    for _ in range(6):
        await h.clock.advance(5)
        sock.push(Pong())
        await spin()
    assert sock.closed_with is None
    h.stop.set()
    assert await h.result() == 0


# ---- backoff ------------------------------------------------------------------------------------


async def test_failed_dials_back_off_from_1_s_doubling_to_60_s_with_seeded_jitter(
    env: Env,
) -> None:
    failures = 9
    h = Harness(env, *[OSError("refused") for _ in range(failures + 1)], seed=11)

    def after(n: int) -> None:
        if n == failures + 1:
            h.stop.set()

    h.connect.on_call = after
    h.start()
    await spin()
    for _ in range(failures):
        await h.clock.advance(100)
    assert await h.result() == 0
    rng = random.Random(11)
    bases = [1, 2, 4, 8, 16, 32, 60, 60, 60]
    assert h.clock.sleeps == [b * (1 + rng.uniform(-0.2, 0.2)) for b in bases]
    assert len(h.connect.calls) == failures + 1
    assert h.status[1] == f"could not connect (OSError); retrying in {h.clock.sleeps[0]:.1f} s"


async def test_a_hub_that_welcomes_then_drops_at_once_is_redialled_with_growing_delays(
    env: Env,
) -> None:
    socks = [FakeSocket() for _ in range(3)]
    h = Harness(env, *socks, seed=3)
    h.start()
    for sock in socks[:2]:
        await welcomed(sock)
        sock.hub_close(1006)
        await spin()
        await h.clock.advance(3)
    await socks[2].until(lambda fs: len(fs) == 1)
    rng = random.Random(3)
    first, second = (b * (1 + rng.uniform(-0.2, 0.2)) for b in (1, 2))
    assert [s for s in h.status if s.startswith("connection lost")] == [
        f"connection lost (closed by the hub, code 1006); reconnecting in {first:.1f} s",
        f"connection lost (closed by the hub, code 1006); reconnecting in {second:.1f} s",
    ]
    h.stop.set()
    assert await h.result() == 0


async def test_backoff_restarts_at_1_s_after_a_link_that_stayed_up_60_s(env: Env) -> None:
    socks = [FakeSocket() for _ in range(3)]
    h = Harness(env, OSError("x"), OSError("x"), *socks, seed=3)
    h.start()
    await spin()
    await h.clock.advance(1.5)  # first backoff (about 1 s)
    await h.clock.advance(3)  # second (about 2 s)
    await welcomed(socks[0])
    for _ in range(12):  # 60 s up, the hub answering every keepalive
        await h.clock.advance(5)
        socks[0].push(Pong())
        await spin()
    assert socks[0].closed_with is None
    socks[0].hub_close(1006)
    await spin()
    await h.clock.advance(2)
    await socks[1].until(lambda fs: len(fs) == 1)
    rng = random.Random(3)
    first, second, third = (b * (1 + rng.uniform(-0.2, 0.2)) for b in (1, 2, 1))
    assert [s for s in h.status if "in " in s and s.endswith(" s")] == [
        f"could not connect (OSError); retrying in {first:.1f} s",
        f"could not connect (OSError); retrying in {second:.1f} s",
        f"connection lost (closed by the hub, code 1006); reconnecting in {third:.1f} s",
    ]
    h.stop.set()
    assert await h.result() == 0


async def test_a_link_up_just_under_60_s_does_not_reset_the_backoff(env: Env) -> None:
    socks = [FakeSocket() for _ in range(2)]
    h = Harness(env, OSError("x"), *socks, seed=3)
    h.start()
    await spin()
    await h.clock.advance(1.5)
    await welcomed(socks[0])
    for _ in range(11):
        await h.clock.advance(5)
        socks[0].push(Pong())
        await spin()
    await h.clock.advance(4.9)  # 59.9 s up
    socks[0].hub_close(1006)
    await spin()
    rng = random.Random(3)
    _, second = (b * (1 + rng.uniform(-0.2, 0.2)) for b in (1, 2))
    assert h.status[-1] == (
        f"connection lost (closed by the hub, code 1006); reconnecting in {second:.1f} s"
    )
    h.stop.set()
    assert await h.result() == 0


# ---- the hub's ping interval is clamped ---------------------------------------------------------


async def test_a_huge_ping_s_is_clamped_to_60_s_for_every_timer(env: Env) -> None:
    first, second = FakeSocket(), FakeSocket()
    first.block = lambda frame: isinstance(frame, Chunk)
    h = Harness(env, first, second)
    env.a.feeds.append(Feed(b"first", end=False))
    h.start()
    await welcomed(first, ping_s=3600)
    assert (first.ping_interval, first.ping_timeout) == (60, 120)
    await h.clock.advance(60)
    assert first.frames()[1:] == [Ping()]  # the connector's own ping, every 60 s
    first.push(request("r1"))
    await first.until(lambda fs: Head("r1", 200, JSON) in fs)
    await spin()
    await h.clock.advance(179)
    assert first.closed_with is None
    await h.clock.advance(1)  # 180 s = 3 x 60 s since the chunk's send began
    assert first.closed_with == (1011, "a send to the hub took over 180 s")
    h.stop.set()
    assert await h.result() == 0


async def test_a_huge_ping_s_still_closes_an_idle_link_after_180_s(env: Env) -> None:
    sock = FakeSocket()
    h = Harness(env, sock, FakeSocket())
    h.start()
    await welcomed(sock, ping_s=3600)
    for _ in range(2):
        await h.clock.advance(60)
    assert sock.closed_with is None
    await h.clock.advance(60)
    assert sock.closed_with == (1011, "no frame read from the hub for 180 s")
    h.stop.set()
    assert await h.result() == 0


# ---- closes the connector's own websockets layer made ------------------------------------------


@pytest.mark.parametrize("echoed", [False, True])
async def test_a_close_websockets_made_itself_is_reported_as_the_connectors(
    env: Env, echoed: bool
) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await welcomed(first)
    sent = Close(1009, "frame exceeds limit")
    if echoed:  # the hub echoed the close the connector sent first
        first.lose(ConnectionClosed(Close(1009, ""), sent, False))
    else:
        first.lose(ConnectionClosed(None, sent, None))
    await spin()
    assert h.status[-1].startswith(
        "connection lost (the connector closed the connection, code 1009: frame exceeds limit); "
        "reconnecting in "
    )
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    h.stop.set()
    assert await h.result() == 0


async def test_the_connector_records_each_transition_in_connector_json(
    env: Env, tmp_path: Path
) -> None:
    import json

    from lite_aicli.upstreams.connector_state import ConnectorState

    def seen() -> tuple[object, object]:
        data = json.loads((tmp_path / "s" / "connector.json").read_text())
        return data["state"], data["account"]

    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    record = ConnectorState(tmp_path / "s", HUB)
    h.task = asyncio.create_task(
        run_connector(hub_config(), token=TOKEN, upstreams=env.layer, sleep=h.clock.sleep,
                      connect=h.connect, on_status=h.status.append, clock=h.clock.time,
                      rng=random.Random(7), stop=h.stop, state=record)
    )  # fmt: skip
    await first.until(lambda fs: len(fs) == 1)
    assert seen() == ("reconnecting", None)
    await welcomed(first)
    assert seen() == ("connected", "default")
    first.hub_close(1011)
    await spin()
    assert seen() == ("reconnecting", None)
    raw = (tmp_path / "s" / "connector.json").read_text()
    assert TOKEN not in raw
    h.stop.set()
    assert await h.result() == 0
    assert seen() == ("stopped", None)


# ---- close codes --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "exit_code", "message"),
    [
        (
            4401,
            3,
            "the hub refused the pairing token (unknown or revoked): "
            "create a new one on the hub and set it here",
        ),
        (4426, 4, "the hub speaks no protocol version this connector knows: upgrade lite-aicli"),
        (
            4001,
            5,
            "another connector took over this account; "
            "if it was not yours, revoke its token on the hub",
        ),
    ],
)
@pytest.mark.parametrize("after_welcome", [False, True])
async def test_a_stop_code_ends_the_connector_with_its_message_and_exit_code(
    env: Env, code: int, exit_code: int, message: str, after_welcome: bool
) -> None:
    sock = FakeSocket()
    h = Harness(env, sock, FakeSocket())
    h.start()
    if after_welcome:
        await welcomed(sock)
    else:
        await sock.until(lambda fs: len(fs) == 1)
    sock.hub_close(code, "reason text the connector ignores")
    assert await h.result() == exit_code
    assert h.status[-1] == message
    assert len(h.connect.calls) == 1
    assert not any("retrying" in s or "reconnecting" in s for s in h.status)


@pytest.mark.parametrize("code", [1000, 1001, 1006, 1011, 4400, 4002, 4999])
async def test_any_other_close_reconnects(env: Env, code: int) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await welcomed(first)
    first.hub_close(code)
    await spin()
    assert h.status[-1].startswith(f"connection lost (closed by the hub, code {code}); ")
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    assert len(h.connect.calls) == 2
    h.stop.set()
    assert await h.result() == 0


# ---- requests across a drop ---------------------------------------------------------------------


async def test_a_request_is_served_and_cancel_bypasses_the_cap(env: Env) -> None:
    sock = FakeSocket()
    h = Harness(env, sock)
    feed = Feed(b"first", end=False)
    env.a.feeds.append(feed)
    h.start()
    await welcomed(sock)
    sock.push(request("r1"))
    await sock.until(lambda fs: Chunk("r1", "first") in fs)
    assert sock.frames()[1:] == [Head("r1", 200, JSON), Chunk("r1", "first")]
    sock.push(Cancel("r1"))
    for _ in range(100):
        if feed.closed:
            break
        await asyncio.sleep(0.01)
    assert feed.closed == 1
    h.stop.set()
    assert await h.result() == 0


async def test_a_request_in_flight_when_the_socket_drops_is_cancelled_before_the_redial(
    env: Env,
) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    feed = Feed(b"first", end=False)
    env.a.feeds.append(feed)
    closed_at_redial: list[int] = []
    h.connect.on_call = lambda n: closed_at_redial.append(feed.closed)
    h.start()
    await welcomed(first)
    first.push(request("r1"))
    await first.until(lambda fs: Chunk("r1", "first") in fs)
    first.hub_close(1006)
    await spin()
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    assert closed_at_redial == [0, 1]  # closed before the second dial
    assert len(env.a.calls) == 1
    h.stop.set()
    assert await h.result() == 0


async def test_stop_waits_for_in_flight_replies_to_close_before_returning(env: Env) -> None:
    sock = FakeSocket()
    h = Harness(env, sock)
    feed = GatedFeed(b"first", end=False)
    env.a.feeds.append(feed)
    h.start()
    await welcomed(sock)
    sock.push(request("r1"))
    await sock.until(lambda fs: Chunk("r1", "first") in fs)
    h.stop.set()
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    await spin()
    assert h.task is not None and not h.task.done()
    feed.gate.set()
    assert await h.result() == 0
    assert feed.closed == 1


async def test_a_send_past_its_deadline_closes_the_socket_and_frees_the_request(
    env: Env,
) -> None:
    first, second = FakeSocket(), FakeSocket()
    first.block = lambda frame: isinstance(frame, Chunk)
    h = Harness(env, first, second)
    feed = Feed(b"first", end=False)
    env.a.feeds.append(feed)
    h.start()
    await welcomed(first, ping_s=5)
    first.push(request("r1"))
    await first.until(lambda fs: Head("r1", 200, JSON) in fs)
    first.push(Pong())  # keeps the idle check quiet: only the send deadline may fire
    await spin()
    await h.clock.advance(14)
    assert first.closed_with is None
    await h.clock.advance(1)  # 15 s = 3 x ping_s since the chunk's send began
    assert first.closed_with == (1011, "a send to the hub took over 15 s")
    for _ in range(100):
        if feed.closed:
            break
        await asyncio.sleep(0.01)
    assert feed.closed == 1
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    h.stop.set()
    assert await h.result() == 0


# ---- frames that break the protocol -------------------------------------------------------------


async def test_a_broken_frame_with_an_id_gets_a_protocol_error_and_the_link_stays(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    sock = FakeSocket()
    h = Harness(env, sock)
    h.start()
    await welcomed(sock)
    caplog.set_level(logging.INFO, logger="lite_aicli.connector.client")
    sock.push('{"t": "request", "id": "r9", "method": "POST", "secret": "prompt text"}')
    await sock.until(lambda fs: len(fs) == 2)
    assert sock.frames()[1] == Error(
        "r9",
        "protocol",
        400,
        "liteaicli_protocol",
        "the connector could not serve the request (protocol)",
    )
    assert sock.closed_with is None
    assert "prompt text" not in caplog.text
    assert "the hub sent a frame that broke the protocol (request r9)" in caplog.text
    h.stop.set()
    assert await h.result() == 0


@pytest.mark.parametrize("raw", ["not json", '{"t": 5}', b"\x00binary"])
async def test_a_broken_frame_without_an_id_closes_4400_and_redials(
    env: Env, raw: str | bytes
) -> None:
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, first, second)
    h.start()
    await welcomed(first)
    first.push(raw)
    await spin()
    assert first.closed_with == (4400, "the hub sent a frame that broke the protocol")
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    h.stop.set()
    assert await h.result() == 0


# ---- the token never leaves the header ----------------------------------------------------------


async def test_the_token_is_in_no_status_log_or_repr(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    first, second = FakeSocket(), FakeSocket()
    h = Harness(env, OSError(TOKEN), first, second)
    h.start()
    await spin()
    await h.clock.advance(2)
    await welcomed(first)
    first.hub_close(1006)
    await spin()
    await h.clock.advance(2)
    await second.until(lambda fs: len(fs) == 1)
    second.hub_close(4401)
    assert await h.result() == 3
    seen = "\n".join([*h.status, caplog.text, repr(h.task)])
    assert TOKEN not in seen
    assert h.status[1] == f"could not connect (OSError); retrying in {h.clock.sleeps[0]:.1f} s"


# ---- token --------------------------------------------------------------------------------------


def test_read_token_reads_a_mode_600_file_and_strips_the_line_end(tmp_path: Path) -> None:
    path = tmp_path / "token"
    path.write_text(f"{TOKEN}\n")
    path.chmod(0o600)
    cfg = replace(hub_config(), token_file=str(path))
    assert read_token(cfg, {"LITEAICLI_TOKEN": "other"}) == TOKEN


def test_read_token_expands_the_home_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "token"
    path.write_text(TOKEN)
    path.chmod(0o600)
    assert read_token(replace(hub_config(), token_file="~/token"), {}) == TOKEN


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660])
def test_read_token_refuses_a_file_others_can_read(tmp_path: Path, mode: int) -> None:
    path = tmp_path / "token"
    path.write_text(TOKEN)
    path.chmod(mode)
    with pytest.raises(ConfigError) as caught:
        read_token(replace(hub_config(), token_file=str(path)), {})
    assert str(caught.value) == f"token_file {path} must have mode 600 (it has {mode:o})"
    assert TOKEN not in str(caught.value)


def test_read_token_refuses_a_missing_or_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "token"
    with pytest.raises(ConfigError) as caught:
        read_token(replace(hub_config(), token_file=str(path)), {})
    assert str(caught.value).startswith(f"cannot read token_file {path}: ")
    path.write_text("\n")
    path.chmod(0o600)
    with pytest.raises(ConfigError) as caught:
        read_token(replace(hub_config(), token_file=str(path)), {})
    assert str(caught.value) == f"token_file {path} is empty"


def test_read_token_takes_the_environment_when_no_file_is_configured() -> None:
    assert read_token(hub_config(), {"LITEAICLI_TOKEN": f" {TOKEN} "}) == TOKEN


@pytest.mark.parametrize("environ", [{}, {"LITEAICLI_TOKEN": ""}, {"LITEAICLI_TOKEN": "  "}])
def test_read_token_with_neither_source_is_a_config_error(environ: dict[str, str]) -> None:
    with pytest.raises(ConfigError) as caught:
        read_token(hub_config(), environ)
    assert str(caught.value) == (
        "no pairing token: set token_file in the configuration or LITEAICLI_TOKEN"
    )


# ---- a real websockets server on loopback -------------------------------------------------------


async def test_a_real_handshake_carries_the_header_and_subprotocol_and_a_close_code_back(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    seen: dict[str, Any] = {}

    async def handler(ws: ServerConnection) -> None:
        assert ws.request is not None
        seen["authorization"] = ws.request.headers.get("Authorization")
        seen["subprotocol"] = ws.subprotocol
        seen["hello"] = decode(str(await ws.recv()))
        await ws.send(encode(Welcome("default", "0.1.0", 20)))
        await ws.close(4001, "replaced")

    async with serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SUBPROTOCOL)]) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = hub_config(f"http://127.0.0.1:{port}/aicli/connect")
        status: list[str] = []
        code = await asyncio.wait_for(
            run_connector(cfg, token=TOKEN, upstreams=env.layer, on_status=status.append), 5.0
        )
    assert code == 5
    assert seen == {
        "authorization": f"Bearer {TOKEN}",
        "subprotocol": SUBPROTOCOL,
        "hello": hello_of(env),
    }
    assert status == [
        f"connecting to ws://127.0.0.1:{port}/aicli/connect",
        "connected to the hub as account default",
        "another connector took over this account; "
        "if it was not yours, revoke its token on the hub",
    ]
    client_records = [r for r in caplog.records if r.name.startswith("websockets.client")]
    ours = [r for r in caplog.records if not r.name.startswith("websockets.server")]
    assert all(TOKEN not in r.getMessage() for r in ours)
    assert client_records == []  # its debug output (handshake headers) is switched off


async def test_a_real_redirect_is_not_followed(env: Env) -> None:
    from websockets.datastructures import Headers
    from websockets.http11 import Response

    def redirect(conn: ServerConnection, request: Any) -> Response:
        return Response(302, "Found", Headers({"Location": "ws://127.0.0.1:1/elsewhere"}), b"")

    async def handler(ws: ServerConnection) -> None:
        raise AssertionError("not reached")

    stop = asyncio.Event()
    clock = FakeClock()
    async with serve(handler, "127.0.0.1", 0, process_request=redirect) as server:
        port = server.sockets[0].getsockname()[1]
        status: list[str] = []

        def on_status(line: str) -> None:
            status.append(line)
            if line.startswith("could not connect"):
                stop.set()

        task = asyncio.create_task(
            run_connector(
                hub_config(f"ws://127.0.0.1:{port}/x"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=on_status,
                sleep=clock.sleep,
                stop=stop,
            )
        )
        assert await asyncio.wait_for(task, 5.0) == 0
    assert status[1].startswith("could not connect (InvalidStatus, HTTP 302); retrying in ")


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
async def test_a_signal_stops_the_connector_cleanly_with_exit_code_0(
    env: Env, sig: signal.Signals
) -> None:
    closed: list[int | None] = []
    welcomed_event = asyncio.Event()

    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send(encode(Welcome("default", "0.1.0", 20)))
        welcomed_event.set()
        with contextlib.suppress(ConnectionClosed):
            await ws.recv()
        closed.append(ws.close_code)

    async with serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SUBPROTOCOL)]) as server:
        port = server.sockets[0].getsockname()[1]
        status: list[str] = []
        task = asyncio.create_task(
            run_until_signalled(
                hub_config(f"ws://127.0.0.1:{port}/aicli/connect"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=status.append,
            )
        )
        await asyncio.wait_for(welcomed_event.wait(), 5.0)
        await spin()
        os.kill(os.getpid(), sig)
        assert await asyncio.wait_for(task, 5.0) == 0
    assert status[-1] == "stopped"
    assert closed == [1001]
    assert env.a.closed and env.b.closed  # the layer was closed before the loop could end
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL


async def test_a_real_hub_that_selects_no_subprotocol_and_closes_4426_stops_the_connector(
    env: Env,
) -> None:
    async def handler(ws: ServerConnection) -> None:
        assert ws.subprotocol is None
        await ws.close(4426, "no common protocol version")

    # The server offers no subprotocol, as the hub does when none of the client's is known.
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        status: list[str] = []
        code = await asyncio.wait_for(
            run_connector(
                hub_config(f"ws://127.0.0.1:{port}/aicli/connect"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=status.append,
                sleep=FakeClock().sleep,  # a backoff would hang: the run must end on the code
            ),
            5.0,
        )
    assert code == 4
    assert status == [
        f"connecting to ws://127.0.0.1:{port}/aicli/connect",
        "the hub speaks no protocol version this connector knows: upgrade lite-aicli",
    ]


async def test_a_real_hub_that_selects_no_subprotocol_and_says_nothing_is_closed_4400(
    env: Env,
) -> None:
    closed: list[int | None] = []
    got: list[object] = []

    async def handler(ws: ServerConnection) -> None:
        with contextlib.suppress(ConnectionClosed):
            got.append(await ws.recv())
        closed.append(ws.close_code)

    stop = asyncio.Event()
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        status: list[str] = []

        def on_status(line: str) -> None:
            status.append(line)
            if line.startswith("connection lost"):
                stop.set()

        code = await asyncio.wait_for(
            run_connector(
                hub_config(f"ws://127.0.0.1:{port}/aicli/connect"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=on_status,
                sleep=FakeClock().sleep,
                stop=stop,
            ),
            5.0,
        )
        for _ in range(200):
            if closed:
                break
            await asyncio.sleep(0.01)
    assert code == 0  # not a stop code: it would reconnect
    assert got == []  # no hello on a link without the subprotocol
    assert closed == [4400]
    assert status[1].startswith(
        "connection lost (the hub did not select the liteaicli.v1 subprotocol); reconnecting in "
    )


async def test_run_until_signalled_records_the_state_in_the_state_dir(
    env: Env, tmp_path: Path
) -> None:
    import json

    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send(encode(Welcome("default", "0.1.0", 20)))
        await ws.close(4001)

    async with serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SUBPROTOCOL)]) as server:
        port = server.sockets[0].getsockname()[1]
        code = await asyncio.wait_for(
            run_until_signalled(
                hub_config(f"ws://127.0.0.1:{port}/aicli/connect"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=lambda line: None,
                state_dir=tmp_path / "s",
            ),
            5.0,
        )
    assert code == 5
    data = json.loads((tmp_path / "s" / "connector.json").read_text())
    assert (data["pid"], data["hub"], data["state"]) == (
        os.getpid(),
        f"ws://127.0.0.1:{port}/aicli/connect",
        "stopped",
    )


# ---- proxies ------------------------------------------------------------------------------------

_PROXY_VARS = (
    "HTTPS_PROXY", "https_proxy", "WSS_PROXY", "wss_proxy", "WS_PROXY", "ws_proxy",
    "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "SOCKS_PROXY", "socks_proxy",
)  # fmt: skip


async def test_a_real_dial_never_goes_through_an_environment_proxy(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits: list[bytes] = []

    async def probe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        hits.append(await reader.read(200))
        writer.close()

    proxy = await asyncio.start_server(probe, "127.0.0.1", 0)
    proxy_port = proxy.sockets[0].getsockname()[1]
    for name in _PROXY_VARS:
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy_port}")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send(encode(Welcome("default", "0.1.0", 20)))
        await ws.close(4001)

    async with (
        proxy,
        serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SUBPROTOCOL)]) as hub,
    ):
        hub_port = hub.sockets[0].getsockname()[1]
        # ws: the real hub is reached directly.
        code = await asyncio.wait_for(
            run_connector(
                hub_config(f"ws://127.0.0.1:{hub_port}/aicli/connect"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=lambda s: None,
            ),
            5.0,
        )
        assert code == 5
        # wss: a dial to a loopback port with no TLS server fails on its own, not at the proxy.
        stop = asyncio.Event()
        status: list[str] = []

        def on_status(line: str) -> None:
            status.append(line)
            if line.startswith("could not connect"):
                stop.set()

        assert (
            await asyncio.wait_for(
                run_connector(
                    hub_config(f"wss://127.0.0.1:{hub_port}/aicli/connect"),
                    token=TOKEN,
                    upstreams=env.layer,
                    on_status=on_status,
                    sleep=FakeClock().sleep,
                    stop=stop,
                ),
                5.0,
            )
            == 0
        )
    assert hits == []
    assert status[1].startswith("could not connect (")


# ---- a second signal ----------------------------------------------------------------------------


async def test_a_second_signal_during_a_slow_shutdown_exits_at_once(env: Env) -> None:
    feed = GatedFeed(b"first", end=False)
    env.a.feeds.append(feed)
    chunk_seen = asyncio.Event()

    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send(encode(Welcome("default", "0.1.0", 20)))
        await ws.send(encode(request("r1")))
        with contextlib.suppress(ConnectionClosed):
            while True:
                if isinstance(decode(str(await ws.recv())), Chunk):
                    chunk_seen.set()

    exits: list[int] = []
    async with serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SUBPROTOCOL)]) as server:
        port = server.sockets[0].getsockname()[1]
        status: list[str] = []
        task = asyncio.create_task(
            run_until_signalled(
                hub_config(f"ws://127.0.0.1:{port}/aicli/connect"),
                token=TOKEN,
                upstreams=env.layer,
                on_status=status.append,
                force_exit=exits.append,
            )
        )
        await asyncio.wait_for(chunk_seen.wait(), 5.0)
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.wait_for(feed.closing.wait(), 5.0)  # the shutdown waits on this close
        await spin()
        assert exits == []
        os.kill(os.getpid(), signal.SIGINT)
        await spin()
        assert exits == [130]
        assert status[-2:] == [
            "stopping; signal again to exit at once",
            "a second signal cut the shutdown short; exiting now",
        ]
        feed.gate.set()
        assert await asyncio.wait_for(task, 5.0) == 0


_CHILD = """
import asyncio, sys, tempfile
from dataclasses import replace
from pathlib import Path
from websockets.asyncio.server import serve
from websockets.typing import Subprotocol
from lite_aicli.connector.client import run_until_signalled
from lite_aicli.protocol import SUBPROTOCOL, Chunk, Request, Welcome, decode, encode
from tests.layer_fakes import Env, GatedFeed, body, config


async def main():
    env = Env(Path(tempfile.mkdtemp()))
    env.a.feeds.append(GatedFeed(b"first", end=False))  # its close never ends

    async def handler(ws):
        await ws.recv()
        await ws.send(encode(Welcome("default", "0.1.0", 20)))
        req = Request("r1", None, "POST", "/v1/chat/completions", (), body().decode())
        await ws.send(encode(req))
        while True:
            if isinstance(decode(str(await ws.recv())), Chunk):
                print("ready", flush=True)

    async with serve(handler, "127.0.0.1", 0, subprotocols=[Subprotocol(SUBPROTOCOL)]) as server:
        port = server.sockets[0].getsockname()[1]
        cfg = replace(config(), hub=f"ws://127.0.0.1:{port}/aicli/connect")
        code = await run_until_signalled(
            cfg, token="t", upstreams=env.layer, on_status=lambda s: print(s, flush=True)
        )
    sys.exit(code)

asyncio.run(main())
"""


@pytest.mark.parametrize(("sig", "code"), [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_a_second_signal_ends_the_process_with_128_plus_the_signal(
    sig: signal.Signals, code: int
) -> None:
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        while (line := proc.stdout.readline()) and line.strip() != "ready":
            pass
        assert line.strip() == "ready", proc.stderr.read() if proc.stderr else ""
        proc.send_signal(sig)
        while (line := proc.stdout.readline()) and "signal again" not in line:
            pass
        started = time.monotonic()
        proc.send_signal(sig)
        out, err = proc.communicate(timeout=5)
        assert proc.returncode == code, err
        assert time.monotonic() - started < 2  # not the 10 s close grace
        assert out.splitlines()[-1] == "a second signal cut the shutdown short; exiting now"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_the_stop_codes_are_the_protocols_token_version_and_replaced_closes() -> None:
    from lite_aicli.connector import client
    from lite_aicli.protocol import CLOSE_BAD_TOKEN, CLOSE_REPLACED, CLOSE_VERSION

    assert {code: exit_code for code, (exit_code, _) in client._STOPS.items()} == {
        CLOSE_BAD_TOKEN: 3,
        CLOSE_VERSION: 4,
        CLOSE_REPLACED: 5,
    }
    assert (CLOSE_BAD_TOKEN, CLOSE_VERSION, CLOSE_REPLACED) == (4401, 4426, 4001)
