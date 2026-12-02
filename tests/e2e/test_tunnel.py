"""End to end (design §14 A3): the official `openai` SDK → the facade (real uvicorn on a loopback
port, in a thread) → the hub → the real connector (in this event loop, over a real WebSocket) →
the upstream layer over fake upstreams (tests/layer_fakes.py). No real model, no vendor CLI.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import openai
import pytest

from lite_aicli.connector.client import run_connector
from lite_aicli.hub import Hub, InMemoryTokenStore
from lite_aicli.hub.registry import Connection
from lite_aicli.upstreams.config import Config
from lite_aicli.upstreams.log import read_tail
from tests.layer_fakes import SSE, Env, Feed, config
from tests.serve_helpers import serve_on_loopback

pytestmark = pytest.mark.posix  # the hub and connector run on POSIX only (design §15)

FACADE_KEY = "e2e-facade-key-" + "k" * 32
MESSAGES: list[Any] = [{"role": "user", "content": "hi"}]
TOOLS: list[Any] = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }
]


def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    obj = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m1",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def completion(message: dict[str, Any], finish: str = "stop") -> bytes:
    obj = {
        "id": "r1",
        "object": "chat.completion",
        "created": 1,
        "model": "m1",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    return json.dumps(obj).encode()


async def until(pred: Callable[[], bool], timeout: float = 5.0) -> None:
    async def wait() -> None:
        while not pred():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), timeout)


@dataclass
class Tunnel:
    hub: Hub
    port: int
    tokens: InMemoryTokenStore
    cfg: Config
    tasks: list[asyncio.Task[int]] = field(default_factory=list)
    stops: list[asyncio.Event] = field(default_factory=list)

    def sdk(self, account: str) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(
            base_url=f"http://127.0.0.1:{self.port}/a/{account}/v1",
            api_key=FACADE_KEY,
            max_retries=0,
            timeout=10,
        )

    async def connect(self, account: str, env: Env) -> tuple[asyncio.Task[int], Connection]:
        """Start a real connector for `account` with a new token; wait until it is the live one."""
        before = self.hub.registry.get(account)
        stop = asyncio.Event()
        task = asyncio.create_task(
            run_connector(
                self.cfg,
                token=self.tokens.add(account, "e2e"),
                upstreams=env.layer,
                on_status=lambda line: None,
                rng=random.Random(1),
                stop=stop,
            )
        )
        self.tasks.append(task)
        self.stops.append(stop)
        await until(lambda: self.hub.registry.get(account) not in (None, before))
        conn = self.hub.registry.get(account)
        assert conn is not None
        return task, conn


@pytest.fixture
async def tunnel() -> AsyncIterator[Tunnel]:
    tokens = InMemoryTokenStore()
    hubs: list[Hub] = []

    def make(port: int) -> Any:
        hubs.append(Hub(tokens, FACADE_KEY))
        return hubs[0].asgi()

    with serve_on_loopback(make) as port:
        cfg = replace(config(), hub=f"http://127.0.0.1:{port}/connect")
        t = Tunnel(hubs[0], port, tokens, cfg)
        try:
            yield t
        finally:
            for stop in t.stops:
                stop.set()
            await asyncio.wait_for(asyncio.gather(*t.tasks, return_exceptions=True), 10)


def headers_of(raw: Any) -> dict[str, str]:
    return {k: raw.headers[k] for k in ("x-liteaicli-account", "x-liteaicli-upstream")}


async def test_a_plain_completion_per_account_through_the_tunnel(
    tunnel: Tunnel, tmp_path: Path
) -> None:
    alice, bob = Env(tmp_path / "alice"), Env(tmp_path / "bob")
    await tunnel.connect("alice", alice)
    await tunnel.connect("bob", bob)
    alice.a.feeds.append(Feed(completion({"role": "assistant", "content": "for alice"})))
    bob.a.feeds.append(Feed(completion({"role": "assistant", "content": "for bob"})))
    async with tunnel.sdk("alice") as sa, tunnel.sdk("bob") as sb:
        raw_a = await sa.chat.completions.with_raw_response.create(model="m1", messages=MESSAGES)
        raw_b = await sb.chat.completions.with_raw_response.create(
            model="m1", messages=[{"role": "user", "content": "bob asks"}]
        )
        reply_a, reply_b = raw_a.parse(), raw_b.parse()
        models = [m.id async for m in sa.models.list()]
    assert reply_a.choices[0].message.content == "for alice"
    assert reply_a.usage is not None and reply_a.usage.total_tokens == 5
    assert reply_b.choices[0].message.content == "for bob"
    assert headers_of(raw_a) == {"x-liteaicli-account": "alice", "x-liteaicli-upstream": "a"}
    assert headers_of(raw_b) == {"x-liteaicli-account": "bob", "x-liteaicli-upstream": "a"}
    [(body_a, _)] = alice.a.calls
    [(body_b, _)] = bob.a.calls
    assert json.loads(body_a) == {"model": "m1", "messages": MESSAGES}
    assert json.loads(body_b) == {
        "model": "m1",
        "messages": [{"role": "user", "content": "bob asks"}],
    }
    assert models == ["m1", "m2", "m3"]
    assert alice.layer._active["a"] == 0 and bob.layer._active["a"] == 0


async def test_a_streamed_completion_through_the_tunnel(tunnel: Tunnel, tmp_path: Path) -> None:
    env = Env(tmp_path)
    await tunnel.connect("alice", env)
    parts = [
        chunk({"role": "assistant", "content": ""}),
        chunk({"content": "hel"}),
        chunk({"content": "lo"}),
        chunk({}, "stop"),
        b"data: [DONE]\n\n",
    ]
    env.a.feeds.append(Feed(*parts, headers=SSE))
    async with tunnel.sdk("alice") as sdk:
        stream = await sdk.chat.completions.create(model="m1", messages=MESSAGES, stream=True)
        events = [e async for e in stream]
    assert "".join(e.choices[0].delta.content or "" for e in events) == "hello"
    assert [e.choices[0].finish_reason for e in events] == [None, None, None, "stop"]
    [(raw, _)] = env.a.calls
    assert json.loads(raw) == {"model": "m1", "messages": MESSAGES, "stream": True}
    assert env.layer._active["a"] == 0


async def test_a_tool_call_through_the_tunnel(tunnel: Tunnel, tmp_path: Path) -> None:
    env = Env(tmp_path)
    await tunnel.connect("alice", env)
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"q": "x"}'},
            }
        ],
    }
    env.a.feeds.append(Feed(completion(message, "tool_calls")))
    async with tunnel.sdk("alice") as sdk:
        reply = await sdk.chat.completions.create(model="m1", messages=MESSAGES, tools=TOOLS)
    [call] = reply.choices[0].message.tool_calls or []
    assert call.type == "function"
    assert (call.id, call.function.name, call.function.arguments) == (
        "call_1",
        "lookup",
        '{"q": "x"}',
    )
    assert reply.choices[0].finish_reason == "tool_calls"
    [(raw, _)] = env.a.calls
    assert json.loads(raw)["tools"] == TOOLS


async def test_a_host_disconnect_mid_stream_releases_the_slot_and_logs_one_line(
    tunnel: Tunnel, tmp_path: Path
) -> None:
    env = Env(tmp_path)
    _, conn = await tunnel.connect("alice", env)
    feed = Feed(chunk({"role": "assistant", "content": "first"}), headers=SSE, end=False)
    env.a.feeds.append(feed)
    async with tunnel.sdk("alice") as sdk:
        stream = await sdk.chat.completions.create(model="m1", messages=MESSAGES, stream=True)
        first = await stream.__anext__()
        assert first.choices[0].delta.content == "first"
        assert env.layer._active["a"] == 1
        await stream.close()  # the host goes away mid-stream
        await until(lambda: env.layer._active["a"] == 0 and feed.closed == 1)
        await until(lambda: conn.in_flight == 0)  # the hub side let go of it too
        await until(lambda: len(read_tail(env.state, 10)) == 1)
        # the slot is free again: the next request is served
        env.a.feeds.append(Feed(completion({"role": "assistant", "content": "again"})))
        again = await sdk.chat.completions.create(model="m1", messages=MESSAGES)
    assert again.choices[0].message.content == "again"
    [cancelled, served] = read_tail(env.state, 10)
    assert (cancelled.upstream, cancelled.model, cancelled.error) == ("a", "m1", "cancelled")
    assert (served.model, served.error) == ("m1", None)


async def test_the_connector_caps_surface_as_429_over_limit(tunnel: Tunnel, tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"daily_requests": 1}))
    await tunnel.connect("alice", env)
    env.a.feeds.append(Feed(completion({"role": "assistant", "content": "the one"})))
    async with tunnel.sdk("alice") as sdk:
        reply = await sdk.chat.completions.create(model="m1", messages=MESSAGES)
        with pytest.raises(openai.RateLimitError) as caught:
            await sdk.chat.completions.create(model="m1", messages=MESSAGES)
    assert reply.choices[0].message.content == "the one"
    assert caught.value.status_code == 429
    assert caught.value.body == {
        "message": "a daily limit of this account is reached",
        "type": "liteaicli_over_limit",
        "param": None,
        "code": None,
    }
    assert len(env.a.calls) == 1  # the capped request never reached the upstream


@contextlib.contextmanager
def facade_log(caplog: pytest.LogCaptureFixture) -> Iterator[list[str]]:
    lines: list[str] = []
    with caplog.at_level(logging.INFO, logger="lite_aicli.hub.facade"):
        yield lines
        lines.extend(r.getMessage() for r in caplog.records if r.name == "lite_aicli.hub.facade")


async def test_a_replace_during_a_stream_cuts_that_stream_as_connector_lost(
    tunnel: Tunnel, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    first_env, second_env = Env(tmp_path / "one"), Env(tmp_path / "two")
    first_task, first_conn = await tunnel.connect("alice", first_env)
    first_env.a.feeds.append(
        Feed(chunk({"role": "assistant", "content": "part"}), headers=SSE, end=False)
    )
    with facade_log(caplog) as lines:
        async with tunnel.sdk("alice") as sdk:
            stream = await sdk.chat.completions.create(model="m1", messages=MESSAGES, stream=True)
            first = await stream.__anext__()
            assert first.choices[0].delta.content == "part"
            _, second_conn = await tunnel.connect("alice", second_env)  # replaces the first (4001)
            with pytest.raises(openai.APIConnectionError) as broken:
                async for _ in stream:
                    pass
            # the HTTP reply ended without its final chunk: never a complete-looking stream
            cause = broken.value.__cause__
            assert type(cause).__name__ == "RemoteProtocolError"  # the SDK's httpx2
            assert "incomplete chunked read" in str(cause)
            assert await asyncio.wait_for(first_task, 10) == 5  # the replaced connector stops
            await until(lambda: any("cut after its head" in r.getMessage() for r in caplog.records))
            second_env.a.feeds.append(Feed(completion({"role": "assistant", "content": "new"})))
            reply = await sdk.chat.completions.create(model="m1", messages=MESSAGES)
    assert lines == ["account alice: a reply was cut after its head (connector_lost)"]
    assert reply.choices[0].message.content == "new"
    assert len(second_env.a.calls) == 1
    await until(lambda: first_env.layer._active["a"] == 0)
    await until(lambda: first_conn.in_flight == 0 and second_conn.in_flight == 0)
