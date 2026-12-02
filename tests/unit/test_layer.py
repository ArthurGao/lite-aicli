"""The `Upstreams` layer over scripted fake upstreams, an injected clock and a tmp state dir."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from lite_aicli.drivers.claude.driver import ClaudeDriver
from lite_aicli.drivers.claude.runner import ClaudeRunner, RunnerOptions
from lite_aicli.upstreams import Upstreams
from lite_aicli.upstreams import layer as layer_module
from lite_aicli.upstreams.base import Upstream
from lite_aicli.upstreams.cli import CliUpstream
from lite_aicli.upstreams.config import FEATURES, CliUpstreamConfig, parse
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
from tests.layer_fakes import (
    END,
    SSE,
    Clock,
    Env,
    FakeUpstream,
    Feed,
    GatedFeed,
    at,
    body,
    config,
    drain,
)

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
    env = Env(tmp_path, config(limits={"daily_tokens": 90 + 2 * first}))
    env.store.add(tokens=90)
    reply = await env.layer.open(raw)  # 90 + its own estimate stays below the cap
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


@pytest.mark.layer_warnings  # provokes a usage failure on purpose
async def test_request_that_cannot_be_counted_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    env = Env(tmp_path)
    env.layer = Upstreams(
        config(a_concurrency=1),
        state_dir=blocker / "state",
        clock=env.clock,
        build=lambda c: FakeUpstream(c.name, c.models, FEATURES, c.max_concurrency),
    )
    with caplog.at_level(logging.WARNING), pytest.raises(UsageUnavailable) as info:
        await env.layer.open(body())
    assert info.value.status == 503
    assert info.value.message == "usage could not be recorded"
    assert str(blocker / "state") in caplog.text  # the path goes only to the local log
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
    est_b = estimate_tokens(len(raw_b))  # b_last carries no content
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


@pytest.mark.layer_warnings  # provokes a usage failure on purpose
@pytest.mark.posix  # chmod 500 does not stop writes on Windows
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


@pytest.mark.posix  # the default state dir is under $HOME/.local on POSIX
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


# --- fix round 1 ---------------------------------------------------------------------------------


def _delta(text: str) -> bytes:
    chunk = {"id": "c", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}}]}
    chunk["choices"][0]["delta"] = {"content": text}  # type: ignore[index]
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


async def test_sse_estimate_counts_content_not_framing(tmp_path: Path) -> None:
    raw = body(stream=True)
    lines = [_delta("ab") for _ in range(1000)]
    framing = sum(len(line) for line in lines)
    done = len(b"data: [DONE]")  # not JSON, so its raw bytes count
    cap = estimate_tokens(len(raw) + 2000 + done) + 1  # far below what the wire bytes would count
    assert estimate_tokens(len(raw) + framing) >= cap
    env = Env(tmp_path, config(limits={"daily_tokens": cap}))
    env.a.feeds.append(Feed(*lines, b"data: [DONE]\n\n", headers=SSE))
    got = await drain(await env.layer.open(raw))
    assert len(got) == 1001
    assert env.store.today().tokens == estimate_tokens(len(raw) + 2000 + done)


async def test_sse_whose_content_crosses_the_cap_is_still_cut(tmp_path: Path) -> None:
    raw = body(stream=True)
    cap = estimate_tokens(len(raw) + 300)  # reached by the 150th delta of two bytes
    env = Env(tmp_path, config(limits={"daily_tokens": cap}))
    feed = Feed(*[_delta("ab") for _ in range(1000)], headers=SSE)
    env.a.feeds.append(feed)
    reply = await env.layer.open(raw)
    got: list[bytes] = []
    with pytest.raises(OverLimit):
        async for c in reply.chunks:
            got.append(c)
    assert len(got) == 149
    assert feed.closed == 1


async def test_sse_content_counts_reasoning_and_tool_call_text(tmp_path: Path) -> None:
    raw = body(stream=True)
    delta = {
        "reasoning_content": "思考",  # 6 UTF-8 bytes
        "tool_calls": [{"index": 0, "function": {"name": "get", "arguments": '{"a":1}'}}],
    }
    line = b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n"
    env = Env(tmp_path)
    env.a.feeds.append(Feed(line, headers=SSE))
    await drain(await env.layer.open(raw))
    assert env.store.today().tokens == estimate_tokens(len(raw) + 6 + 3 + 7)


async def test_sse_lines_that_do_not_parse_or_are_too_long_count_raw(tmp_path: Path) -> None:
    raw = body(stream=True)
    bad = b"data: {not json"
    long_line = b'data: {"choices":[{"delta":{"content":"' + b"x" * 70_000 + b'"}}]}'
    env = Env(tmp_path)
    env.a.feeds.append(Feed(bad + b"\n\n", long_line[:40_000], long_line[40_000:] + b"\n\n"))
    env.a.feeds[0].headers = SSE
    await drain(await env.layer.open(raw))
    assert env.store.today().tokens == estimate_tokens(len(raw) + len(bad) + len(long_line))


async def test_json_reply_still_counts_wire_bytes(tmp_path: Path) -> None:
    raw = body()
    reply_body = json.dumps({"choices": [{"message": {"content": "ab"}}]}).encode()
    env = Env(tmp_path)
    env.a.feeds.append(Feed(reply_body))
    await drain(await env.layer.open(raw))
    assert env.store.today().tokens == estimate_tokens(len(raw) + len(reply_body))


@pytest.mark.parametrize(("extra", "accepted"), [(0, False), (1, True)])
async def test_arrival_counts_the_requests_own_estimate(
    tmp_path: Path, extra: int, accepted: bool
) -> None:
    raw = body()
    env = Env(tmp_path, config(limits={"daily_tokens": 40 + estimate_tokens(len(raw)) + extra}))
    env.store.add(tokens=40)
    env.a.feeds.append(Feed())  # an empty reply adds nothing to the estimate
    if accepted:
        await drain(await env.layer.open(raw))
    else:
        with pytest.raises(OverLimit):
            await env.layer.open(raw)
    assert len(env.a.calls) == (1 if accepted else 0)


async def test_request_cap_holds_against_another_process_between_check_and_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(tmp_path, config(limits={"daily_requests": 1}))
    other = UsageStore(env.state, env.clock)  # stands for a second process on the same state dir
    real_today = UsageStore.today

    def stale_today(self: UsageStore) -> Any:
        seen = real_today(self)
        if self is not other:
            other.add(requests=1)  # the other process counts its request right after our check
        return seen

    monkeypatch.setattr(UsageStore, "today", stale_today)
    with pytest.raises(OverLimit):
        await env.layer.open(body())
    assert env.calls() == 0
    monkeypatch.setattr(UsageStore, "today", real_today)
    assert env.store.today().requests == 1  # ours was never added
    env.clock.now = at(30)
    await drain(await env.layer.open(body()))  # the slot was given back


async def test_day_total_is_reread_at_most_every_250_ms(tmp_path: Path) -> None:
    raw = body(stream=True)
    env = Env(tmp_path, config(limits={"daily_tokens": 1000}))
    other = UsageStore(env.state, env.clock)
    feed = Feed(_delta("a"), end=False, headers=SSE)
    env.a.feeds.append(feed)
    reply = await env.layer.open(raw)
    assert await reply.chunks.__anext__() == _delta("a")
    other.add(tokens=990)  # another process
    env.mono.now += 0.249
    feed.push(_delta("b"))
    assert await reply.chunks.__anext__() == _delta("b")  # not re-read yet
    env.mono.now += 0.001
    feed.push(_delta("c"))
    with pytest.raises(OverLimit):
        await reply.chunks.__anext__()
    await reply.aclose()


async def test_tokens_added_in_this_process_are_seen_without_a_reread(tmp_path: Path) -> None:
    raw_b = body(model="m3", stream=True)
    sent = b'{"x":"' + b"y" * 3000 + b'"}'
    est_a = estimate_tokens(len(body()) + len(sent))
    cap = estimate_tokens(len(raw_b) + 1) + est_a + 1  # B's second delta crosses only with A's
    env = Env(tmp_path, config(limits={"daily_tokens": cap}), b_features=FEATURES)
    feed_b = Feed(_delta("a"), end=False, headers=SSE)
    env.b.feeds.append(feed_b)
    env.a.feeds.append(Feed(sent))
    reply_b = await env.layer.open(raw_b)
    assert await reply_b.chunks.__anext__() == _delta("a")
    await drain(await env.layer.open(body()))  # A ends; its tokens go to the store
    feed_b.push(_delta("b" * 30))
    with pytest.raises(OverLimit):  # the cache is fresh, but A's tokens are counted
        await reply_b.chunks.__anext__()
    await reply_b.aclose()


@pytest.mark.layer_warnings  # provokes a usage failure on purpose
async def test_usage_store_failure_mid_stream_cuts_with_usage_unavailable(tmp_path: Path) -> None:
    env = Env(tmp_path, config(a_concurrency=1, limits={"daily_tokens": 10_000}))
    feed = Feed(_delta("a"), end=False, headers=SSE)
    env.a.feeds.append(feed)
    reply = await env.layer.open(body(stream=True))
    assert await reply.chunks.__anext__() == _delta("a")
    lock = env.state / "usage.json.lock"
    os.chmod(lock, 0)
    try:
        env.mono.now += 1
        feed.push(_delta("b"))
        with pytest.raises(UsageUnavailable):
            await reply.chunks.__anext__()
        assert feed.closed == 1
    finally:
        os.chmod(lock, 0o600)
    await reply.aclose()
    await drain(await env.layer.open(body()))  # the slot was released


def _http_layer(tmp_path: Path, reply_json: dict[str, Any]) -> Upstreams:
    import httpx

    from lite_aicli.upstreams.http import HttpUpstream

    def handler(request: httpx.Request) -> httpx.Response:
        content = json.dumps(reply_json).encode()
        headers = {"content-type": "application/json"}
        return httpx.Response(200, headers=headers, stream=httpx.ByteStream(content))

    def build(c: UpstreamConfig) -> Upstream:
        assert not isinstance(c, CliUpstreamConfig)
        return HttpUpstream(c, transport=httpx.MockTransport(handler))

    return Upstreams(config(), state_dir=tmp_path / "s", clock=Clock(at(29)), build=build)


@pytest.mark.parametrize(("reported", "trusted"), [(0, False), (5, True)])
async def test_http_upstream_reporting_zero_counts_the_estimate(
    tmp_path: Path, reported: int, trusted: bool
) -> None:
    answer = {
        "choices": [{"message": {"content": "z" * 3000}}],
        "usage": {"total_tokens": reported},
    }
    layer = _http_layer(tmp_path, answer)
    assert all(not u.trust_reported_usage for u in layer.upstreams)
    raw = body()
    try:
        reply = await layer.open(raw)
        wire = b"".join(await drain(reply))
    finally:
        await layer.aclose()
    expected = reported if trusted else estimate_tokens(len(raw) + len(wire))
    assert UsageStore(tmp_path / "s", Clock(at(29))).today().tokens == expected
    [line] = read_tail(tmp_path / "s", 10)
    assert (line.tokens, line.tokens_estimated) == (expected, not trusted)


async def test_cli_upstream_reporting_zero_counts_zero(tmp_path: Path) -> None:
    from claude_agent_sdk import TextBlock

    from tests.fakes import assistant, result

    fq = FakeQuery(
        [
            init_message("none"),
            assistant(TextBlock("z" * 3000)),
            result(usage={"input_tokens": 0, "output_tokens": 0}),
        ]
    )
    cfg = parse({"upstreams": {"sub": {"kind": "cli", "driver": "claude", "models": ["m"]}}})

    def build(c: UpstreamConfig) -> Upstream:
        assert isinstance(c, CliUpstreamConfig)
        runner = ClaudeRunner(query=fq, transport_factory=RecordingTransport)
        return CliUpstream(c, driver=ClaudeDriver(runner))

    layer = Upstreams(cfg, state_dir=tmp_path / "s", clock=Clock(at(29)), build=build)
    assert all(u.trust_reported_usage for u in layer.upstreams)
    raw = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()
    reply = await layer.open(raw)
    assert b'"total_tokens":0' in b"".join(await drain(reply))
    await layer.aclose()
    assert UsageStore(tmp_path / "s", Clock(at(29))).today().tokens == 0


# --- fix round 2: every string counts except framing keys ----------------------------------------

_TEXT = "t" * 1000


@pytest.mark.parametrize(
    "choice",
    [
        {"index": 0, "delta": {"content": [{"type": "text", "text": _TEXT}]}},
        {"index": 0, "delta": {"reasoning": _TEXT}},
        {"index": 0, "delta": {"refusal": _TEXT}},
        {"index": 0, "text": _TEXT},
        {"index": 0, "delta": {"function_call": {"name": "f", "arguments": _TEXT}}},
        {"index": 0, "delta": {}, "padding_nobody_knows": _TEXT},
    ],
    ids=["content-parts", "reasoning", "refusal", "legacy-text", "function_call", "unknown-key"],
)
async def test_any_text_in_a_delta_counts_toward_the_cap(
    tmp_path: Path, choice: dict[str, Any]
) -> None:
    line = b"data: " + json.dumps({"id": "c", "choices": [choice]}).encode() + b"\n\n"
    env = Env(tmp_path, config(limits={"daily_tokens": 5000}))
    feed = Feed(*[line] * 200, headers=SSE)
    env.a.feeds.append(feed)
    reply = await env.layer.open(body(stream=True))
    got: list[bytes] = []
    with pytest.raises(OverLimit):
        async for c in reply.chunks:
            got.append(c)
    assert len(got) < 20  # about 333 tokens a line: cut around the 15th
    assert feed.closed == 1
    await reply.aclose()


async def test_framing_values_do_not_count(tmp_path: Path) -> None:
    raw = body(stream=True)
    frame = {
        "id": "chatcmpl-" + "x" * 50,
        "object": "chat.completion.chunk",
        "model": "some-model-name",
        "system_fingerprint": "fp_" + "y" * 20,
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "héllo",  # 6 UTF-8 bytes
                    "tool_calls": [{"index": 0, "type": "function", "id": "call_1"}],
                },
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
    }
    line = b"data: " + json.dumps(frame).encode() + b"\n\n"
    env = Env(tmp_path)
    env.a.feeds.append(Feed(line, headers=SSE))
    await drain(await env.layer.open(raw))
    assert env.store.today().tokens == estimate_tokens(len(raw) + 6)


@pytest.mark.posix  # Windows' smaller stack: the test's own json.dumps recurses too deep
async def test_deeply_nested_delta_does_not_crash_the_count(tmp_path: Path) -> None:
    nested: Any = "abc"
    for _ in range(5000):
        nested = [nested]
    line = b"data: " + json.dumps({"choices": [{"delta": {"x": nested}}]}).encode() + b"\n\n"
    raw = body(stream=True)
    env = Env(tmp_path)
    env.a.feeds.append(Feed(line, headers=SSE))
    await drain(await env.layer.open(raw))
    assert env.store.today().tokens == estimate_tokens(len(raw) + 3)  # json parses this depth


# --- final fix wave A1: the token cap across processes (shared reservations) ---------------------

_TTL_S = 300.0 + 60.0  # the fake config's timeout_s plus the margin


def _pair(tmp_path: Path, cap: int) -> tuple[Env, Env]:
    """Two layers on one state dir: two processes, as far as the usage file can tell."""
    cfg = config(limits={"daily_tokens": cap})
    return Env(tmp_path, cfg), Env(tmp_path, cfg)


async def test_a_second_process_is_refused_at_arrival_by_the_firsts_reservation(
    tmp_path: Path,
) -> None:
    raw = body()
    est = estimate_tokens(len(raw))
    one, two = _pair(tmp_path, 2 * est)
    env_reply = await one.layer.open(raw)  # holds `est` while its reply is pending
    with pytest.raises(OverLimit):
        await two.layer.open(raw)
    assert two.calls() == 0
    assert two.store.today().requests == 1  # the refused request was not counted
    await drain(env_reply)
    assert one.store.reserved_tokens() == 0
    with pytest.raises(OverLimit):  # the first one's final tokens now count instead
        await two.layer.open(raw)


async def test_a_stream_is_cut_when_another_processes_reservation_grows(tmp_path: Path) -> None:
    raw = body(stream=True)
    est = estimate_tokens(len(raw))
    cap = 2 * est + 200
    one, two = _pair(tmp_path, cap)
    feed_one = Feed(_delta("a"), end=False, headers=SSE)
    feed_two = Feed(_delta("b"), end=False, headers=SSE)
    one.a.feeds.append(feed_one)
    two.a.feeds.append(feed_two)
    reply_one = await one.layer.open(raw)
    reply_two = await two.layer.open(raw)
    assert await reply_one.chunks.__anext__() == _delta("a")
    assert await reply_two.chunks.__anext__() == _delta("b")
    two.mono.now += 0.25
    feed_two.push(_delta("x" * 450))  # about 150 tokens more, written to two's reservation
    assert await reply_two.chunks.__anext__() == _delta("x" * 450)
    feed_one.push(_delta("a"))  # one has not re-read yet: still within the cap
    assert await reply_one.chunks.__anext__() == _delta("a")
    one.mono.now += 0.25
    feed_one.push(_delta("y" * 150))
    with pytest.raises(OverLimit):
        await reply_one.chunks.__anext__()
    assert feed_one.closed == 1
    await reply_one.aclose()
    await reply_two.aclose()


async def test_a_reservation_of_a_dead_process_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lite_aicli.upstreams import usage

    raw = body()
    est = estimate_tokens(len(raw))
    one, two = _pair(tmp_path, 2 * est)
    held = await two.layer.open(raw)  # the "other process" holds `est` and then dies
    with pytest.raises(OverLimit):
        await one.layer.open(raw)
    data = json.loads((one.state / "usage.json").read_text())
    for entry in data["reservations"].values():
        entry["pid"] = 999_999
    (one.state / "usage.json").write_text(json.dumps(data))
    monkeypatch.setattr(usage, "pid_alive", lambda pid: pid != 999_999)
    await drain(await one.layer.open(raw))
    assert len(one.a.calls) == 1
    await held.aclose()


async def test_a_crashed_processes_reservation_stops_counting_after_its_ttl(
    tmp_path: Path,
) -> None:
    raw = body()
    est = estimate_tokens(len(raw))
    one, two = _pair(tmp_path, 2 * est)
    await two.layer.open(raw)  # never released: the process "crashed" holding it
    one.clock.now = at(29) + timedelta(seconds=_TTL_S - 1)
    with pytest.raises(OverLimit):
        await one.layer.open(raw)
    one.clock.now = at(29) + timedelta(seconds=_TTL_S + 1)
    await drain(await one.layer.open(raw))
    assert len(one.a.calls) == 1


async def test_the_reservation_ttl_is_refreshed_by_every_update(tmp_path: Path) -> None:
    raw = body(stream=True)
    one, _ = _pair(tmp_path, 10_000)
    feed = Feed(_delta("a"), end=False, headers=SSE)
    one.a.feeds.append(feed)
    reply = await one.layer.open(raw)
    one.clock.now = at(29) + timedelta(seconds=100)
    await reply.chunks.__anext__()
    [entry] = json.loads((one.state / "usage.json").read_text())["reservations"].values()
    assert entry["expires"] == one.clock.now.timestamp() + _TTL_S
    await reply.aclose()


async def test_release_adds_the_final_total_once_and_drops_the_reservation(
    tmp_path: Path,
) -> None:
    env = Env(tmp_path, config(limits={"daily_tokens": 10_000}))
    env.a.feeds.append(Feed(b'{"usage":{"total_tokens":12}}'))
    reply = await env.layer.open(body())
    assert env.store.reserved_tokens() == estimate_tokens(len(body()))
    await drain(reply)
    await reply.aclose()
    assert env.store.today().tokens == 12
    assert env.store.reserved_tokens() == 0
    assert "reservations" not in json.loads((env.state / "usage.json").read_text())


async def test_a_busy_refusal_gives_its_reservation_back(tmp_path: Path) -> None:
    env = Env(tmp_path, config(a_concurrency=1, limits={"daily_tokens": 10_000}))
    env.a.feeds.append(Feed(b"x", end=False))
    first = await env.layer.open(body())
    with pytest.raises(Busy):
        await env.layer.open(body())
    assert env.store.reserved_tokens() == estimate_tokens(len(body()))
    await first.aclose()
    assert env.store.reserved_tokens() == 0


@pytest.mark.layer_warnings  # provokes a usage failure on purpose
async def test_a_reservation_that_cannot_be_written_is_usage_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(tmp_path, config(a_concurrency=1, limits={"daily_tokens": 10_000}))

    def broken(self: UsageStore, **kwargs: Any) -> bool:
        raise PermissionError(13, "denied")

    real = UsageStore.reserve
    monkeypatch.setattr(UsageStore, "reserve", broken)
    with pytest.raises(UsageUnavailable):
        await env.layer.open(body())
    assert env.calls() == 0
    assert env.store.today().requests == 0
    monkeypatch.setattr(UsageStore, "reserve", real)
    await drain(await env.layer.open(body()))  # the slot was never taken


# --- final fix wave A2: a cli stream's usage comes from the driver ------------------------------


def _cli_layer(tmp_path: Path, fq: FakeQuery) -> Upstreams:
    cfg = parse({"upstreams": {"sub": {"kind": "cli", "driver": "claude", "models": ["m"]}}})

    def build(c: UpstreamConfig) -> Upstream:
        assert isinstance(c, CliUpstreamConfig)
        runner = ClaudeRunner(query=fq, transport_factory=RecordingTransport)
        return CliUpstream(c, driver=ClaudeDriver(runner))

    return Upstreams(cfg, state_dir=tmp_path / "s", clock=Clock(at(29)), build=build)


@pytest.mark.parametrize("include_usage", [False, True])
async def test_a_cli_stream_counts_the_runs_reported_total(
    tmp_path: Path, include_usage: bool
) -> None:
    from claude_agent_sdk import TextBlock

    from tests.fakes import assistant, result, stream_text

    fq = FakeQuery(
        [
            init_message("none"),
            stream_text("z" * 3000),
            assistant(TextBlock("z" * 3000)),
            result(usage={"input_tokens": 20, "output_tokens": 22}),
        ]
    )
    layer = _cli_layer(tmp_path, fq)
    request: dict[str, Any] = {
        "model": "m",
        "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    if include_usage:
        request["stream_options"] = {"include_usage": True}
    wire = b"".join(await drain(await layer.open(json.dumps(request).encode())))
    await layer.aclose()
    assert (b'"total_tokens":42' in wire) is include_usage
    assert UsageStore(tmp_path / "s", Clock(at(29))).today().tokens == 42
    [line] = read_tail(tmp_path / "s", 10)
    assert (line.tokens, line.tokens_estimated) == (42, False)


async def test_a_reply_usage_that_is_not_an_int_falls_back_to_the_scan(tmp_path: Path) -> None:
    from lite_aicli.upstreams.base import UpstreamReply

    env = Env(tmp_path)
    feed = Feed(b'{"usage":{"total_tokens":7}}')
    real_open = env.a.open

    async def with_usage(raw: bytes, parsed: Any) -> UpstreamReply:
        reply = await real_open(raw, parsed)
        reply.usage = lambda: None
        return reply

    env.a.feeds.append(feed)
    env.a.open = with_usage  # type: ignore[method-assign,assignment]
    await drain(await env.layer.open(body()))
    assert env.store.today().tokens == 7


# --- final fix wave A4: duplicate or case-variant top-level keys --------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        b'{"model":"m1","Model":"x","messages":[]}',
        b'{"model":"x","model":"m1","messages":[]}',
        b'{"model":"m1","Tools":[{"type":"function"}],"messages":[]}',
        b'{"model":"m1","Stream":true,"messages":[]}',
        '{"model":"m1","\u017ftream":true,"messages":[]}'.encode(),  # casefolds to stream
        b'{"model":"m1","STREAM_OPTIONS":{},"messages":[]}',
        b'{"model":"m1","Response_Format":{},"messages":[]}',
        b'{"model":"m1","Messages":[],"messages":[]}',
        b'{"model":"m1","messages":[],"seed":1,"seed":2}',
    ],
    ids=[
        "Model",
        "dup-model",
        "Tools",
        "Stream",
        "long-s-stream",
        "STREAM_OPTIONS",
        "Response_Format",
        "Messages",
        "dup-other",
    ],
)
async def test_duplicate_or_case_variant_top_level_keys_are_refused(
    tmp_path: Path, raw: bytes
) -> None:
    env = Env(tmp_path)
    with pytest.raises(BadRequest) as info:
        await env.layer.open(raw)
    # a fixed message naming at most the framing key: no request text is echoed
    assert info.value.message in {"the request body repeats a top-level key"} | {
        f"the request body has a top-level key that differs from `{name}` only in case"
        for name in ("model", "tools", "stream", "stream_options", "response_format", "messages")
    }
    assert env.calls() == 0


async def test_repeated_keys_below_the_top_level_and_other_case_variants_pass(
    tmp_path: Path,
) -> None:
    raw = (
        b'{"model":"m1","messages":[{"role":"user","content":"hi","Role":"x"}],'
        b'"Temperature":1,"temperature":1}'
    )
    env = Env(tmp_path)
    await drain(await env.layer.open(raw))
    assert env.a.calls[0][0] == raw  # the bytes are unchanged


# --- final fix wave C2: one line splitter; a bare-CR stream counts per line ----------------------


async def test_a_bare_cr_stream_is_read_line_by_line(tmp_path: Path) -> None:
    env = Env(tmp_path)
    chunks = [
        _delta("hello")[:-2] + b"\r\r",
        b'data: {"choices":[],"usage":{"total_tokens":9}}\r\r',
        b"data: [DONE]\r\r",
    ]
    env.a.feeds.append(Feed(*chunks, headers=SSE))
    assert await drain(await env.layer.open(body(stream=True))) == chunks
    assert env.store.today().tokens == 9


# --- final fix wave round 2 -----------------------------------------------------------------------


async def test_a_reservation_with_a_huge_pid_does_not_break_the_layer(tmp_path: Path) -> None:
    """I-1: os.kill raises OverflowError for pid >= 2**31; such an entry is dropped."""
    env = Env(tmp_path, config(limits={"daily_tokens": 10_000}))
    env.state.mkdir()
    (env.state / "usage.json").write_text(
        '{"days":{},"reservations":{"k":{"pid":2147483648,"tokens":1,"expires":9e18}}}'
    )
    await drain(await env.layer.open(body()))
    assert len(env.a.calls) == 1
    assert "k" not in json.loads((env.state / "usage.json").read_text()).get("reservations", {})


@pytest.mark.layer_warnings  # provokes a usage failure on purpose
async def test_finish_never_raises_whatever_the_usage_write_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """I-1: the single end of a reply logs a failed usage write by its type only."""
    env = Env(tmp_path, config(limits={"daily_tokens": 10_000}))
    env.a.feeds.append(Feed(b"secret reply"))
    reply = await env.layer.open(body())

    def broken(self: UsageStore, key: str, *, add_tokens: int) -> Any:
        raise RuntimeError("secret detail")

    monkeypatch.setattr(UsageStore, "release", broken)
    with caplog.at_level(logging.WARNING):
        assert await drain(reply) == [b"secret reply"]
    assert "RuntimeError" in caplog.text
    assert "secret" not in caplog.text
    [line] = read_tail(env.state, 10)  # the log line is still written
    assert line.status == 200
    assert env.layer._active["a"] == 0


def _cli_layer_with(tmp_path: Path, fq: FakeQuery, limits: dict[str, int]) -> Upstreams:
    cfg = parse(
        {
            "upstreams": {"sub": {"kind": "cli", "driver": "claude", "models": ["m"]}},
            "limits": limits,
        }
    )

    def build(c: UpstreamConfig) -> Upstream:
        assert isinstance(c, CliUpstreamConfig)
        runner = ClaudeRunner(query=fq, transport_factory=RecordingTransport)
        return CliUpstream(c, driver=ClaudeDriver(runner))

    return Upstreams(cfg, state_dir=tmp_path / "s", clock=Clock(at(29)), build=build)


def _cli_raw(**extra: Any) -> bytes:
    request = {"model": "m", "messages": [{"role": "user", "content": "hi"}], **extra}
    return json.dumps(request).encode()


def _counted(tmp_path: Path) -> tuple[int, int, bool]:
    [line] = read_tail(tmp_path / "s", 10)
    return (
        UsageStore(tmp_path / "s", Clock(at(29))).today().tokens,
        line.tokens,
        line.tokens_estimated,
    )


async def test_a_cli_stream_closed_early_counts_the_usage_so_far(tmp_path: Path) -> None:
    """I-2: measured 19,510 real tokens counted as 30 before this."""
    from tests.fakes import message_start, stream_text

    fq = FakeQuery(
        [
            init_message("none"),
            message_start(input_tokens=5, cache_read_input_tokens=19_000),
            stream_text("He"),
        ],
        hang=True,
    )
    layer = _cli_layer_with(tmp_path, fq, {})
    reply = await layer.open(_cli_raw(stream=True))
    await reply.chunks.__anext__()
    await reply.aclose()
    await layer.aclose()
    stored, logged, estimated = _counted(tmp_path)
    assert stored == logged == 19_005
    assert estimated  # not the run's final count
    assert fq.closed


async def test_a_cut_cli_stream_counts_the_usage_so_far(tmp_path: Path) -> None:
    from tests.fakes import message_start, stream_text

    fq = FakeQuery(
        [
            init_message("none"),
            message_start(input_tokens=5, cache_read_input_tokens=19_000),
            stream_text("x" * 2000),
        ],
        hang=True,
    )
    layer = _cli_layer_with(tmp_path, fq, {"max_reply_bytes": 1024})
    reply = await layer.open(_cli_raw(stream=True))
    with pytest.raises(OverLimit):
        await drain(reply)
    await layer.aclose()
    assert _counted(tmp_path)[0] == 19_005


async def test_a_cli_stream_closed_early_never_counts_less_than_the_estimate(
    tmp_path: Path,
) -> None:
    from tests.fakes import message_start, stream_text

    fq = FakeQuery(
        [init_message("none"), message_start(input_tokens=1), stream_text("y" * 3000)], hang=True
    )
    layer = _cli_layer_with(tmp_path, fq, {})
    raw = _cli_raw(stream=True)
    reply = await layer.open(raw)
    await reply.chunks.__anext__()  # the role chunk: framing only
    await reply.chunks.__anext__()  # 3000 bytes of text
    await reply.aclose()
    await layer.aclose()
    assert _counted(tmp_path)[0] == estimate_tokens(len(raw) + 3000)  # more than the 1 reported


async def test_a_finished_cli_stream_counts_the_results_total(tmp_path: Path) -> None:
    from claude_agent_sdk import TextBlock

    from tests.fakes import assistant, message_start, result, stream_text

    fq = FakeQuery(
        [
            init_message("none"),
            message_start(input_tokens=5, cache_read_input_tokens=19_000),
            stream_text("He"),
            assistant(TextBlock("He")),
            result(usage={"input_tokens": 30, "output_tokens": 12}),
        ]
    )
    layer = _cli_layer_with(tmp_path, fq, {})
    await drain(await layer.open(_cli_raw(stream=True)))
    await layer.aclose()
    assert _counted(tmp_path) == (42, 42, False)


async def test_a_buffered_cli_stream_cancelled_counts_twice_the_body_estimate(
    tmp_path: Path,
) -> None:
    """Nothing of a buffered stream (tools offered) is sent before its run ends: leaving before
    that cancels a run whose usage is unknown."""
    fq = FakeQuery([init_message("none")], hang=True)
    layer = _cli_layer_with(tmp_path, fq, {})
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    raw = _cli_raw(stream=True, tools=tools)
    task = asyncio.ensure_future(layer.open(raw))
    await asyncio.wait_for(fq.started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await layer.aclose()
    assert _counted(tmp_path) == (
        2 * estimate_tokens(len(raw)),
        2 * estimate_tokens(len(raw)),
        True,
    )


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            b'{"model":"m1","messages":[],"response_format":{"type":"text","type":"json_object"}}',
            "the request field `response_format` repeats a key",
        ),
        (
            b'{"model":"m1","messages":[],"response_format":{"Type":"json_object"}}',
            "the request field `response_format` has a key that differs from `type` only in case",
        ),
        (
            b'{"model":"m1","messages":[],"stream_options":{"include_usage":false,'
            b'"include_usage":true}}',
            "the request field `stream_options` repeats a key",
        ),
        (
            b'{"model":"m1","messages":[],"stream_options":{"Include_Usage":true}}',
            "the request field `stream_options` has a key that differs from `include_usage` "
            "only in case",
        ),
    ],
    ids=["rf-dup-type", "rf-Type", "so-dup", "so-case"],
)
async def test_response_format_and_stream_options_keys_are_checked_too(
    tmp_path: Path, raw: bytes, message: str
) -> None:
    """M-1."""
    env = Env(tmp_path)
    with pytest.raises(BadRequest) as info:
        await env.layer.open(raw)
    assert info.value.message == message
    assert env.calls() == 0


async def test_other_keys_in_response_format_and_stream_options_pass(tmp_path: Path) -> None:
    raw = (
        b'{"model":"m1","messages":[],"stream":true,'
        b'"response_format":{"type":"json_schema","json_schema":{"a":1,"a":2}},'
        b'"stream_options":{"include_usage":true,"Other":1,"other":2}}'
    )
    env = Env(tmp_path)
    await drain(await env.layer.open(raw))
    assert env.a.calls[0][0] == raw


# --- round 3: the mid-stream cut uses the run's usage so far -----------------------------------


async def test_a_cli_stream_is_cut_when_its_usage_so_far_reaches_the_cap(tmp_path: Path) -> None:
    from claude_agent_sdk import TextBlock

    from tests.fakes import assistant, message_start, result, stream_text

    fq = FakeQuery(
        [
            init_message("none"),
            message_start(input_tokens=5, cache_read_input_tokens=19_000),
            stream_text("He"),
            stream_text("llo"),
            assistant(TextBlock("Hello")),
            result(usage={"input_tokens": 19_005, "output_tokens": 2}),
        ]
    )
    layer = _cli_layer_with(tmp_path, fq, {"daily_tokens": 10_000})
    reply = await layer.open(_cli_raw(stream=True))  # the body's estimate is far below the cap
    got: list[bytes] = []
    with pytest.raises(OverLimit):
        async for chunk in reply.chunks:
            got.append(chunk)
    assert got == []  # cut at the first chunk, when message_start's count is already known
    await reply.aclose()
    await layer.aclose()
    assert _counted(tmp_path)[0] == 19_005
    assert fq.closed


async def test_the_reservation_carries_the_usage_so_far(tmp_path: Path) -> None:
    from tests.fakes import message_start, stream_text

    fq = FakeQuery(
        [
            init_message("none"),
            message_start(input_tokens=5, cache_read_input_tokens=900),
            stream_text("He"),
        ],
        hang=True,
    )
    layer = _cli_layer_with(tmp_path, fq, {"daily_tokens": 100_000})
    reply = await layer.open(_cli_raw(stream=True))
    await reply.chunks.__anext__()
    assert UsageStore(tmp_path / "s", Clock(at(29))).reserved_tokens() == 905
    await reply.aclose()
    await layer.aclose()


async def _cancel_mid_stream(env: Env, feed: GatedFeed) -> asyncio.Task[None]:
    """A consumer waiting on the next chunk, cancelled: the reply's close starts in its cleanup."""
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
    await asyncio.wait_for(feed.closing.wait(), 1.0)
    return task


async def test_a_second_cancel_does_not_interrupt_an_upstream_close(tmp_path: Path) -> None:
    env = Env(tmp_path, config(a_concurrency=1))
    feed = GatedFeed(b"one", end=False)
    task = await _cancel_mid_stream(env, feed)
    task.cancel()  # the caller gives up again while the upstream is still cleaning up
    await asyncio.sleep(0.01)
    feed.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1.0)
    assert feed.closed == 1
    assert [line.error for line in read_tail(env.state, 10)] == ["cancelled"]
    await drain(await env.layer.open(body()))  # the slot is free


@pytest.mark.layer_warnings  # a close that never ends is abandoned with a warning
async def test_a_hung_upstream_close_is_abandoned_after_the_grace_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(layer_module, "CLOSE_GRACE_S", 0.1)
    env = Env(tmp_path, config(a_concurrency=1))
    feed = GatedFeed(b"one", end=False)  # the gate is never opened
    loop = asyncio.get_running_loop()
    started = loop.time()
    task = await _cancel_mid_stream(env, feed)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1.0)
    assert loop.time() - started < 0.6
    assert feed.closed == 0
    assert [line.error for line in read_tail(env.state, 10)] == ["cancelled"]
    await drain(await env.layer.open(body()))  # the slot is free
    warnings = [r.getMessage() for r in caplog.records if r.name == "lite_aicli.upstreams.layer"]
    assert warnings == ["closing an upstream reply took over 0.1 s; it was abandoned"]
