"""The `Upstreams` layer over scripted fake upstreams, an injected clock and a tmp state dir."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from lite_aicli.drivers.claude.driver import ClaudeDriver
from lite_aicli.drivers.claude.runner import ClaudeRunner, RunnerOptions
from lite_aicli.upstreams import Upstreams
from lite_aicli.upstreams.base import Upstream, UpstreamReply
from lite_aicli.upstreams.cli import CliUpstream
from lite_aicli.upstreams.config import FEATURES, CliUpstreamConfig, Config, parse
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
from lite_aicli.upstreams.layer import UpstreamConfig
from lite_aicli.upstreams.log import read_tail
from lite_aicli.upstreams.usage import UsageStore, estimate_tokens
from tests.fakes import FakeQuery, RecordingTransport, init_message

TZ = timezone(timedelta(hours=10))
END = object()


def at(day: int, hour: int = 12, minute: int = 0, second: int = 0) -> datetime:
    return datetime(2026, 11, day, hour, minute, second, tzinfo=TZ)


class Clock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


class Feed:
    """One scripted reply: chunks (or exceptions) are pushed; END ends it."""

    def __init__(
        self,
        *items: object,
        status: int = 200,
        headers: dict[str, str] | None = None,
        end: bool = True,
    ) -> None:
        self.status = status
        self.headers = headers if headers is not None else {"content-type": "application/json"}
        self.queue: asyncio.Queue[object] = asyncio.Queue()
        for item in items:
            self.queue.put_nowait(item)
        if end:
            self.queue.put_nowait(END)
        self.closed = 0

    def push(self, *items: object) -> None:
        for item in items:
            self.queue.put_nowait(item)

    async def chunks(self) -> AsyncIterator[bytes]:
        while True:
            item = await self.queue.get()
            if item is END:
                return
            if isinstance(item, BaseException):
                raise item
            assert isinstance(item, bytes)
            yield item

    async def close(self) -> None:
        self.closed += 1


class FakeUpstream:
    def __init__(
        self, name: str, models: tuple[str, ...], features: frozenset[str], max_concurrency: int
    ) -> None:
        self.name = name
        self.models = models
        self.features = features
        self.max_concurrency = max_concurrency
        self.feeds: list[Feed] = []
        self.calls: list[tuple[bytes, dict[str, Any]]] = []
        self.open_raises: BaseException | None = None
        self.closed = False

    async def open(self, body: bytes, parsed: Mapping[str, Any]) -> UpstreamReply:
        self.calls.append((body, dict(parsed)))
        if self.open_raises is not None:
            raise self.open_raises
        feed = self.feeds.pop(0) if self.feeds else Feed(b'{"ok":true}')
        return UpstreamReply(feed.status, feed.headers, feed.chunks(), feed.close)

    async def aclose(self) -> None:
        self.closed = True


def config(
    *,
    limits: dict[str, int] | None = None,
    a_concurrency: int = 2,
    log_bodies: bool = False,
) -> Config:
    return parse(
        {
            "upstreams": {
                "a": {
                    "kind": "http",
                    "base_url": "http://127.0.0.1:1",
                    "models": ["m1", "m2"],
                    "max_concurrency": a_concurrency,
                },
                "b": {"kind": "http", "base_url": "http://127.0.0.1:2", "models": ["m3"]},
            },
            "limits": limits or {},
            "log_bodies": log_bodies,
        }
    )


class Env:
    def __init__(
        self,
        tmp_path: Path,
        cfg: Config | None = None,
        *,
        features: frozenset[str] = FEATURES,
        b_features: frozenset[str] = frozenset(),
        now: datetime | None = None,
    ) -> None:
        self.state = tmp_path / "state"
        self.clock = Clock(now or at(29))
        self.fakes: dict[str, FakeUpstream] = {}

        def build(c: UpstreamConfig) -> Upstream:
            feats = features if c.name == "a" else b_features
            fake = FakeUpstream(c.name, c.models, feats, c.max_concurrency)
            self.fakes[c.name] = fake
            return fake

        self.layer = Upstreams(cfg or config(), state_dir=self.state, clock=self.clock, build=build)
        self.store = UsageStore(self.state, self.clock)

    @property
    def a(self) -> FakeUpstream:
        return self.fakes["a"]

    @property
    def b(self) -> FakeUpstream:
        return self.fakes["b"]

    def calls(self) -> int:
        return len(self.a.calls) + len(self.b.calls)


def body(**fields: Any) -> bytes:
    data: dict[str, Any] = {"model": "m1", "messages": [{"role": "user", "content": "hi"}]}
    data.update(fields)
    return json.dumps(data).encode()


async def drain(reply: UpstreamReply) -> list[bytes]:
    try:
        return [c async for c in reply.chunks]
    finally:
        await reply.aclose()


# --- step 1-4: each failure before anything reaches an upstream -----------------------------------


@pytest.mark.parametrize("raw", [b"not json", b"[1,2]", b'"x"', b"\xff\xfe", b"[" * 100_000])
async def test_body_must_be_a_json_object(tmp_path: Path, raw: bytes) -> None:
    env = Env(tmp_path)
    with pytest.raises(BadRequest) as info:
        await env.layer.open(raw)
    assert "request" in info.value.message
    assert env.calls() == 0


@pytest.mark.parametrize("model", [None, "", 3, ["m1"]])
async def test_model_must_be_a_non_empty_string(tmp_path: Path, model: Any) -> None:
    env = Env(tmp_path)
    raw = json.dumps({"messages": []} if model is None else {"model": model}).encode()
    with pytest.raises(BadRequest) as info:
        await env.layer.open(raw)
    assert "model" in info.value.message
    assert env.calls() == 0


async def test_unknown_upstream_name_is_bad_request_naming_the_header(tmp_path: Path) -> None:
    env = Env(tmp_path)
    with pytest.raises(BadRequest) as info:
        await env.layer.open(body(), upstream="nope")
    assert "X-LiteAICLI-Upstream" in info.value.message
    assert "nope" not in info.value.message
    assert env.calls() == 0


async def test_model_not_listed_anywhere_or_not_by_the_named_upstream(tmp_path: Path) -> None:
    env = Env(tmp_path)
    with pytest.raises(ModelNotAllowed) as info:
        await env.layer.open(body(model="secret-model"))
    assert "secret-model" not in info.value.message
    with pytest.raises(ModelNotAllowed):
        await env.layer.open(body(model="m3"), upstream="a")
    assert env.calls() == 0


async def test_routing_by_model_and_by_name(tmp_path: Path) -> None:
    env = Env(tmp_path)
    await drain(await env.layer.open(body(model="m3")))
    await drain(await env.layer.open(body(model="m2")))
    await drain(await env.layer.open(body(model="m1"), upstream="a"))
    assert [p["model"] for _, p in env.a.calls] == ["m2", "m1"]
    assert [p["model"] for _, p in env.b.calls] == ["m3"]
    assert env.b.calls[0][0] == body(model="m3")  # the caller's bytes, unchanged


TOOLS = [{"type": "function", "function": {"name": "f"}}]


@pytest.mark.parametrize(
    ("fields", "feature"),
    [
        ({"tools": TOOLS}, "tools"),
        ({"response_format": {"type": "json_schema", "json_schema": {}}}, "structured"),
        ({"response_format": {"type": "json_object"}}, "structured"),
        ({"stream": True}, "stream"),
    ],
)
async def test_unsupported_feature_names_it(
    tmp_path: Path, fields: dict[str, Any], feature: str
) -> None:
    env = Env(tmp_path)
    with pytest.raises(UnsupportedFeature) as info:
        await env.layer.open(body(model="m3", **fields))
    assert f"`{feature}`" in info.value.message
    assert env.calls() == 0


@pytest.mark.parametrize(
    "fields",
    [{"tools": []}, {"response_format": {"type": "text"}}, {"stream": False}],
)
async def test_features_not_asked_for_pass(tmp_path: Path, fields: dict[str, Any]) -> None:
    env = Env(tmp_path)
    await drain(await env.layer.open(body(model="m3", **fields)))
    assert len(env.b.calls) == 1


async def test_supported_features_pass(tmp_path: Path) -> None:
    env = Env(tmp_path)
    raw = body(tools=TOOLS, stream=True, response_format={"type": "json_schema"})
    await drain(await env.layer.open(raw))
    assert len(env.a.calls) == 1


# --- step 5: caps ---------------------------------------------------------------------------------


async def test_daily_requests_cap_and_the_next_day(tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"daily_requests": 2}), now=at(29, 23, 59))
    for _ in range(2):
        await drain(await env.layer.open(body()))
    with pytest.raises(OverLimit):
        await env.layer.open(body())
    assert len(env.a.calls) == 2

    env.clock.now = at(30, 0, 0)
    await drain(await env.layer.open(body()))
    assert len(env.a.calls) == 3
    assert env.store.today().requests == 1


async def test_daily_tokens_at_cap_refuses_at_once_until_midnight(tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"daily_tokens": 100}), now=at(29, 23, 0))
    env.store.add(tokens=100)
    with pytest.raises(OverLimit):
        await env.layer.open(body())
    assert env.calls() == 0
    assert env.store.today().requests == 0  # a refused request is not counted

    env.clock.now = at(30, 0, 1)
    await drain(await env.layer.open(body()))
    assert len(env.a.calls) == 1


async def test_in_flight_estimates_count_at_arrival(tmp_path: Path) -> None:
    raw = body()
    first = estimate_tokens(len(raw))
    env = Env(tmp_path, config(limits={"daily_tokens": 90 + first}))
    env.store.add(tokens=90)
    reply = await env.layer.open(raw)  # 90 + its own estimate is at the cap only with it
    with pytest.raises(OverLimit):
        await env.layer.open(raw)
    assert len(env.a.calls) == 1
    await reply.aclose()


# --- step 6: busy ---------------------------------------------------------------------------------


async def test_second_request_while_first_streams_is_busy(tmp_path: Path) -> None:
    env = Env(tmp_path, config(a_concurrency=1))
    env.a.feeds.append(Feed(b"data: 1\n\n", end=False))
    first = await env.layer.open(body())
    assert await first.chunks.__anext__() == b"data: 1\n\n"
    with pytest.raises(Busy):
        await env.layer.open(body())
    assert len(env.a.calls) == 1
    # the other upstream has its own counter
    await drain(await env.layer.open(body(model="m3")))
    await first.aclose()


@pytest.mark.parametrize("ending", ["normal", "error", "early_close", "never_iterated"])
async def test_slot_released_after_each_ending(tmp_path: Path, ending: str) -> None:
    env = Env(tmp_path, config(a_concurrency=1))
    feed = Feed(b"x", end=False)
    env.a.feeds.append(feed)
    reply = await env.layer.open(body())
    if ending == "normal":
        feed.push(END)
        assert await drain(reply) == [b"x"]
    elif ending == "error":
        feed.push(UpstreamLost("lost"))
        with pytest.raises(UpstreamLost):
            await drain(reply)
    elif ending == "early_close":
        assert await reply.chunks.__anext__() == b"x"
        await reply.aclose()
    else:
        await reply.aclose()
    await drain(await env.layer.open(body()))  # the next request is not busy
    assert len(env.a.calls) == 2
    assert feed.closed == 1
    assert len(read_tail(env.state, 10)) == 2


async def test_cli_upstream_second_request_is_busy_at_once(tmp_path: Path) -> None:
    """The driver has its own semaphore; the layer's Busy must fire before anything waits on it."""
    fq = FakeQuery([init_message("none")], hang=True)
    cfg = parse(
        {
            "upstreams": {
                "sub": {"kind": "cli", "driver": "claude", "models": ["m"], "max_concurrency": 1}
            }
        }
    )

    def build(c: UpstreamConfig) -> Upstream:
        assert isinstance(c, CliUpstreamConfig)
        runner = ClaudeRunner(
            RunnerOptions(max_concurrency=c.max_concurrency),
            query=fq,
            transport_factory=RecordingTransport,
        )
        return CliUpstream(c, driver=ClaudeDriver(runner))

    layer = Upstreams(cfg, state_dir=tmp_path / "s", clock=Clock(at(29)), build=build)
    raw = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
    first = asyncio.ensure_future(layer.open(raw))
    await asyncio.wait_for(fq.started.wait(), 1)
    loop = asyncio.get_running_loop()
    started = loop.time()
    with pytest.raises(Busy):
        await asyncio.wait_for(layer.open(raw), 0.5)
    assert loop.time() - started < 0.05
    assert len(fq.calls) == 1

    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert fq.closed
    [line] = read_tail(tmp_path / "s", 10)
    assert (line.upstream, line.model, line.error) == ("sub", "m", "cancelled")
    await layer.aclose()


# --- step 7: counting -----------------------------------------------------------------------------


async def test_request_that_cannot_be_counted_is_refused(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    env = Env(tmp_path)
    env.layer = Upstreams(
        config(a_concurrency=1),
        state_dir=blocker / "state",
        clock=env.clock,
        build=lambda c: FakeUpstream(c.name, c.models, FEATURES, c.max_concurrency),
    )
    with pytest.raises(UsageUnavailable) as info:
        await env.layer.open(body())
    assert info.value.status == 503
    assert str(blocker / "state") in info.value.message
    assert "hi" not in info.value.message.replace(str(blocker), "")
    up = env.layer.upstreams[0]
    assert isinstance(up, FakeUpstream) and up.calls == []
    with pytest.raises(UsageUnavailable):  # the slot was given back: still unavailable, not busy
        await env.layer.open(body())


# --- the wrapped reply: token and size cut-offs ---------------------------------------------------


async def test_token_cap_crossed_mid_stream_cuts_and_closes(tmp_path: Path) -> None:
    raw = body(stream=True)
    base = len(raw)
    chunk = b"d" * 30  # 10 tokens each, from base onwards
    cap = estimate_tokens(base + 90)  # reached when the third chunk arrives
    env = Env(tmp_path, config(limits={"daily_tokens": cap}))
    feed = Feed(chunk, chunk, chunk, chunk, headers={"content-type": "text/event-stream"})
    env.a.feeds.append(feed)
    reply = await env.layer.open(raw)
    got: list[bytes] = []
    with pytest.raises(OverLimit):
        async for c in reply.chunks:
            got.append(c)
    assert got == [chunk, chunk]
    assert feed.closed == 1
    await reply.aclose()
    assert feed.closed == 1
    assert env.store.today().tokens == estimate_tokens(base + 90)
    [line] = read_tail(env.state, 10)
    assert (line.status, line.error, line.tokens_estimated) == (200, "liteaicli_over_limit", True)


async def test_two_in_flight_the_one_that_crosses_is_cut(tmp_path: Path) -> None:
    """Review Focus 2."""
    raw_a = body(stream=True)
    raw_b = body(model="m3", stream=True)
    sse = {"content-type": "text/event-stream"}
    b_last = b'data: {"choices":[],"usage":{"total_tokens":5}}\n\n'
    est_a1 = estimate_tokens(len(raw_a) + 30)
    est_b = estimate_tokens(len(raw_b) + len(b_last))
    cap = est_a1 + est_b + 5  # A's second 30 bytes cross it
    env = Env(tmp_path, config(limits={"daily_tokens": cap}), b_features=FEATURES)
    feed_a = Feed(b"a" * 30, end=False, headers=sse)
    feed_b = Feed(b_last, end=False, headers=sse)
    env.a.feeds.append(feed_a)
    env.b.feeds.append(feed_b)

    reply_a = await env.layer.open(raw_a)
    reply_b = await env.layer.open(raw_b)
    assert await reply_a.chunks.__anext__() == b"a" * 30
    assert await reply_b.chunks.__anext__() == b_last
    feed_a.push(b"a" * 30)
    with pytest.raises(OverLimit):
        await reply_a.chunks.__anext__()
    assert feed_a.closed == 1
    feed_b.push(END)
    assert [c async for c in reply_b.chunks] == []
    await reply_a.aclose()
    await reply_b.aclose()
    assert feed_b.closed == 1

    assert env.store.today().tokens == estimate_tokens(len(raw_a) + 60) + 5
    lines = read_tail(env.state, 10)
    assert [(e.upstream, e.error, e.tokens, e.tokens_estimated) for e in lines] == [
        ("a", "liteaicli_over_limit", estimate_tokens(len(raw_a) + 60), True),
        ("b", None, 5, False),
    ]


async def test_max_reply_bytes(tmp_path: Path) -> None:
    env = Env(tmp_path, config(limits={"max_reply_bytes": 1024}))
    feed = Feed(b"x" * 600, b"y" * 424, b"z")
    env.a.feeds.append(feed)
    reply = await env.layer.open(body())
    got: list[bytes] = []
    with pytest.raises(OverLimit) as info:
        async for c in reply.chunks:
            got.append(c)
    assert got == [b"x" * 600, b"y" * 424]  # exactly at the limit is still allowed
    assert "max_reply_bytes" in info.value.message
    assert feed.closed == 1
    await reply.aclose()
    assert env.store.today().tokens == estimate_tokens(len(body()) + 1025)


# --- reported usage -------------------------------------------------------------------------------


async def test_reported_usage_replaces_the_estimate_json(tmp_path: Path) -> None:
    env = Env(tmp_path)
    reply_body = b'{"choices":[{"message":{"content":"' + b"w" * 3000 + b'"}}],'
    env.a.feeds.append(Feed(reply_body, b'"usage":{"total_tokens":7}}'))
    await drain(await env.layer.open(body()))
    assert env.store.today().tokens == 7
    [line] = read_tail(env.state, 10)
    assert (line.tokens, line.tokens_estimated) == (7, False)


@pytest.mark.parametrize(
    "usage", ['{"total_tokens":-1}', '{"total_tokens":true}', '{"total_tokens":1.5}', "null", "3"]
)
async def test_invalid_reported_usage_keeps_the_estimate(tmp_path: Path, usage: str) -> None:
    env = Env(tmp_path)
    reply_body = f'{{"usage":{usage}}}'.encode()
    env.a.feeds.append(Feed(reply_body))
    raw = body()
    await drain(await env.layer.open(raw))
    assert env.store.today().tokens == estimate_tokens(len(raw) + len(reply_body))


async def test_reported_usage_replaces_the_estimate_sse(tmp_path: Path) -> None:
    env = Env(tmp_path)
    chunks = [
        b'data: {"choices":[{"delta":{"content":"hi"}}],"usage":null}\n\n',
        b'data: {"choices":[],"usage":{"total',  # the usage line split across chunks
        b'_tokens":9}}\r\n\r\ndata: {"choices":[],"usage":null}\n\n',
        b"data: [DONE]\n\n",
    ]
    env.a.feeds.append(Feed(*chunks, headers={"content-type": "text/event-stream; charset=utf-8"}))
    assert await drain(await env.layer.open(body(stream=True))) == chunks
    assert env.store.today().tokens == 9


async def test_sse_line_longer_than_the_buffer_is_skipped(tmp_path: Path) -> None:
    env = Env(tmp_path)
    long_line = b'data: {"pad":"' + b"p" * 70_000 + b'","usage":{"total_tokens":1}}\n\n'
    good = b'data: {"usage":{"total_tokens":4}}\n\n'
    sse = {"content-type": "text/event-stream"}
    env.a.feeds.append(Feed(good, long_line[:40_000], long_line[40_000:], headers=sse))
    await drain(await env.layer.open(body(stream=True)))
    assert env.store.today().tokens == 4


async def test_error_status_passes_through_and_counts_its_estimate(tmp_path: Path) -> None:
    env = Env(tmp_path)
    err = b'{"error":{"message":"m"},"usage":{"total_tokens":1}}'
    env.a.feeds.append(Feed(err, status=429, headers={"content-type": "application/json"}))
    raw = body()
    reply = await env.layer.open(raw)
    assert reply.status == 429
    assert await drain(reply) == [err]
    assert env.store.today().tokens == estimate_tokens(len(raw) + len(err))
    [line] = read_tail(env.state, 10)
    assert (line.status, line.error, line.tokens_estimated) == (429, None, True)


# --- the log --------------------------------------------------------------------------------------


async def test_one_log_line_with_exact_fields(tmp_path: Path) -> None:
    env = Env(tmp_path, now=at(29, 9, 30))
    feed = Feed(b'{"usage":{"total_tokens":12}}', end=False)
    env.a.feeds.append(feed)
    reply = await env.layer.open(body(model="m2"))
    env.clock.now = at(29, 9, 30, 2) + timedelta(milliseconds=500)
    feed.push(END)
    await drain(reply)
    lines = (env.state / "log.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {
            "time": "2026-11-29T09:30:00+10:00",
            "upstream": "a",
            "model": "m2",
            "status": 200,
            "duration_s": 2.5,
            "tokens": 12,
            "tokens_estimated": False,
            "error": None,
            "request": None,
            "reply": None,
        }
    ]
    assert env.store.today().requests == 1


async def test_log_bodies_writes_request_and_capped_reply(tmp_path: Path) -> None:
    env = Env(tmp_path, config(log_bodies=True))
    env.a.feeds.append(Feed(b"r" * 40_000, b"s" * 40_000))
    raw = body()
    await drain(await env.layer.open(raw))
    [line] = read_tail(env.state, 10)
    assert line.request == raw.decode()
    assert line.reply == "r" * 40_000 + "s" * (65_536 - 40_000)


async def test_no_bodies_in_the_log_by_default(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"secret reply"))
    await drain(await env.layer.open(body(messages=[{"role": "user", "content": "secret q"}])))
    text = (env.state / "log.jsonl").read_text()
    assert "secret" not in text


async def test_open_failure_is_logged_counted_and_releases_the_slot(tmp_path: Path) -> None:
    env = Env(tmp_path, config(a_concurrency=1))
    env.a.open_raises = UpstreamUnreachable("down")
    raw = body()
    with pytest.raises(UpstreamUnreachable):
        await env.layer.open(raw)
    env.a.open_raises = None
    await drain(await env.layer.open(raw))  # not busy
    first, _ = read_tail(env.state, 10)
    assert (first.status, first.error, first.tokens) == (
        502,
        "liteaicli_upstream_unreachable",
        estimate_tokens(len(raw)),
    )
    assert env.store.today().requests == 2


async def test_upstream_error_mid_reply_is_logged_by_type_only(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"part", UpstreamLost("upstream said: secret")))
    with pytest.raises(UpstreamLost):
        await drain(await env.layer.open(body()))
    [line] = read_tail(env.state, 10)
    assert (line.status, line.error) == (200, "liteaicli_upstream_lost")
    assert "secret" not in (env.state / "log.jsonl").read_text()


async def test_unexpected_exception_from_chunks_is_logged_by_class_name(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"part", RuntimeError("secret")))
    with pytest.raises(RuntimeError):
        await drain(await env.layer.open(body()))
    [line] = read_tail(env.state, 10)
    assert line.error == "RuntimeError"


async def test_cancellation_while_iterating_finishes_once(tmp_path: Path) -> None:
    env = Env(tmp_path, config(a_concurrency=1))
    feed = Feed(b"one", end=False)
    env.a.feeds.append(feed)
    reply = await env.layer.open(body())
    got: list[bytes] = []

    async def consume() -> None:
        try:
            async for c in reply.chunks:
                got.append(c)
        finally:
            await reply.aclose()

    task = asyncio.ensure_future(consume())
    while not got:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert feed.closed == 1
    [line] = read_tail(env.state, 10)
    assert line.error == "cancelled"
    await drain(await env.layer.open(body()))  # the slot is free


async def test_early_close_is_logged_as_closed(tmp_path: Path) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"one", b"two"))
    reply = await env.layer.open(body())
    await reply.chunks.__anext__()
    await reply.aclose()
    await reply.aclose()
    [line] = read_tail(env.state, 10)
    assert line.error == "closed"
    assert env.store.today().tokens == estimate_tokens(len(body()) + 3)


async def test_failed_final_accounting_does_not_fail_a_delivered_reply(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    env = Env(tmp_path)
    env.a.feeds.append(Feed(b"secret reply text"))
    reply = await env.layer.open(body())  # counted: the state dir exists now
    os.chmod(env.state, 0o500)
    try:
        with caplog.at_level(logging.WARNING):
            assert await drain(reply) == [b"secret reply text"]
    finally:
        os.chmod(env.state, 0o700)
    assert "secret" not in caplog.text
    assert any(r.levelno == logging.WARNING for r in caplog.records)
    assert env.store.today().tokens == 0


# --- models, upstreams, aclose --------------------------------------------------------------------


def test_models_is_the_exact_list(tmp_path: Path) -> None:
    env = Env(tmp_path)
    assert env.layer.models() == [
        {"id": "m1", "object": "model", "owned_by": "a"},
        {"id": "m2", "object": "model", "owned_by": "a"},
        {"id": "m3", "object": "model", "owned_by": "b"},
    ]
    assert [u.name for u in env.layer.upstreams] == ["a", "b"]


async def test_aclose_closes_every_upstream(tmp_path: Path) -> None:
    env = Env(tmp_path)
    await env.layer.aclose()
    assert env.a.closed and env.b.closed


def test_default_build_makes_http_upstreams_and_default_state_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lite_aicli.upstreams.http import HttpUpstream

    monkeypatch.setenv("HOME", str(tmp_path))
    layer = Upstreams(config())
    assert all(isinstance(u, HttpUpstream) for u in layer.upstreams)

    async def go() -> None:
        try:
            with pytest.raises(UpstreamUnreachable):  # nothing listens on 127.0.0.1:1
                await layer.open(body())
        finally:
            await layer.aclose()

    asyncio.run(go())
    [line] = read_tail(tmp_path / ".local" / "state" / "liteaicli", 10)
    assert line.error == "liteaicli_upstream_unreachable"


def test_errors_are_aicli_errors() -> None:
    assert issubclass(UsageUnavailable, AicliError)


def test_importing_the_layer_loads_no_server_or_sdk() -> None:
    import subprocess
    import sys

    code = (
        "import lite_aicli.upstreams.layer, sys;"
        "from lite_aicli.upstreams import Upstreams;"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'claude_agent_sdk', 'starlette', 'uvicorn', 'httpx'}))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
