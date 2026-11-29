"""CliUpstream over the Claude driver on the fake SDK (tests/fakes.py); no process starts."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import Any

import pytest
from claude_agent_sdk import TextBlock

from lite_aicli.drivers.claude.driver import ClaudeDriver
from lite_aicli.drivers.claude.runner import ClaudeRunner
from lite_aicli.upstreams.base import Upstream, UpstreamReply, reply_header_allowed
from lite_aicli.upstreams.cli import CliUpstream
from lite_aicli.upstreams.config import CliUpstreamConfig
from lite_aicli.upstreams.errors import UpstreamLost
from tests.fakes import (
    FakeQuery,
    RecordingTransport,
    assistant,
    init_message,
    result,
    stream_text,
)

INIT = init_message("none")
# Offering a tool makes a stream buffered: the run finishes before the first chunk, so a failure
# of the run is still a reply (a plain-text stream sends its first chunk before the run starts).
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
CONFIG = CliUpstreamConfig(name="sub", driver="claude", models=("m",))


def upstream(fq: FakeQuery) -> CliUpstream:
    runner = ClaudeRunner(query=fq, transport_factory=RecordingTransport)
    driver = ClaudeDriver(runner, clock=lambda: 7.9, new_id=lambda: "abc")
    return CliUpstream(CONFIG, driver=driver)


def request(**extra: Any) -> dict[str, Any]:
    return {"model": "m", "messages": [{"role": "user", "content": "hi"}], **extra}


async def open_(up: CliUpstream, parsed: dict[str, Any]) -> UpstreamReply:
    return await up.open(json.dumps(parsed).encode(), parsed)


async def drain(reply: UpstreamReply) -> list[bytes]:
    try:
        return [c async for c in reply.chunks]
    finally:
        await reply.aclose()


def test_it_satisfies_the_upstream_protocol() -> None:
    up: Upstream = upstream(FakeQuery([]))
    assert (up.name, up.models, up.max_concurrency) == ("sub", ("m",), 2)
    assert up.features == frozenset({"tools", "structured", "stream"})


async def test_a_whole_reply_is_one_compact_json_chunk() -> None:
    fq = FakeQuery([INIT, assistant(TextBlock("Hello 你好")), result()])
    reply = await open_(upstream(fq), request())

    assert reply.status == 200
    assert reply.headers == {"content-type": "application/json"}
    assert await drain(reply) == [
        '{"id":"chatcmpl-abc","object":"chat.completion","created":7,"model":"m","choices":'
        '[{"index":0,"message":{"role":"assistant","content":"Hello 你好"},'
        '"finish_reason":"stop","logprobs":null}],'
        '"usage":{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15}}'.encode()
    ]


async def test_a_stream_is_sse_data_lines_then_done() -> None:
    fq = FakeQuery(
        [INIT, stream_text("He"), stream_text("llo"), assistant(TextBlock("Hello")), result()]
    )
    reply = await open_(upstream(fq), request(stream=True))

    assert (reply.status, reply.headers) == (200, {"content-type": "text/event-stream"})
    chunks = await drain(reply)

    def line(delta: dict[str, Any], finish: str | None = None) -> bytes:
        body = {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 7,
            "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": None}],
        }
        return b"data: " + json.dumps(body, separators=(",", ":")).encode() + b"\n\n"

    assert chunks == [
        line({"role": "assistant", "content": ""}),
        line({"content": "He"}),
        line({"content": "llo"}),
        line({}, "stop"),
        b"data: [DONE]\n\n",
    ]
    assert fq.closed


async def test_a_bad_request_is_a_400_reply_and_the_sdk_is_never_called() -> None:
    fq = FakeQuery([INIT, result()])
    bad = {"model": "m", "messages": []}

    for parsed in (bad, {**bad, "stream": True}):
        reply = await open_(upstream(fq), parsed)
        assert reply.status == 400
        assert reply.headers == {"content-type": "application/json"}
        body = json.loads(b"".join(await drain(reply)))
        assert body["error"]["type"] == "invalid_request_error"
    assert fq.calls == []


@pytest.mark.parametrize("stream", [False, True])
async def test_a_rate_limit_from_the_run_is_a_429_reply(stream: bool) -> None:
    fq = FakeQuery([INIT, assistant(error="rate_limit")])
    reply = await open_(upstream(fq), request(stream=stream, tools=TOOLS))

    assert reply.status == 429
    assert reply.headers == {"content-type": "application/json"}
    assert json.loads(b"".join(await drain(reply)))["error"]["type"] == "liteaicli_upstream_quota"
    assert fq.closed


async def test_a_failure_after_chunks_is_upstream_lost_without_done() -> None:
    fq = FakeQuery([INIT, stream_text("He"), assistant(error="rate_limit")])
    reply = await open_(upstream(fq), request(stream=True))
    assert reply.status == 200
    seen: list[bytes] = []

    with pytest.raises(UpstreamLost) as raised:
        async for c in reply.chunks:
            seen.append(c)
    await reply.aclose()

    assert len(seen) == 2
    assert all(c.startswith(b"data: {") for c in seen)
    assert b"[DONE]" not in b"".join(seen)
    assert "sub" in raised.value.message
    assert "liteaicli_upstream_quota" in raised.value.message
    assert fq.closed


async def test_an_unexpected_exception_before_chunks_is_a_502_reply_without_its_text() -> None:
    fq = FakeQuery([], raises=ValueError("secret prompt text"))
    for stream in (False, True):
        reply = await open_(upstream(fq), request(stream=stream, tools=TOOLS))
        assert reply.status == 502
        raw = b"".join(await drain(reply))
        assert json.loads(raw)["error"]["type"] == "liteaicli_upstream_error"
        assert b"secret" not in raw


class _BreaksAfterFirst:
    name = "fake"
    features: frozenset[str] = frozenset()

    def ignored(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        return ()

    async def complete(self, request: Mapping[str, Any]) -> dict[str, Any]:
        raise AssertionError

    async def stream(self, request: Mapping[str, Any]) -> AsyncIterator[dict[str, Any]]:
        yield {"a": 1}
        raise RuntimeError("secret upstream text")

    async def aclose(self) -> None:
        return None


async def test_an_unexpected_exception_after_chunks_is_upstream_lost_naming_only_its_type() -> None:
    up = CliUpstream(CONFIG, driver=_BreaksAfterFirst())
    reply = await open_(up, request(stream=True))

    with pytest.raises(UpstreamLost) as raised:
        _ = [c async for c in reply.chunks]

    assert "RuntimeError" in raised.value.message
    assert "secret" not in raised.value.message


async def test_ignored_params_are_named_in_a_header() -> None:
    fq = FakeQuery([INIT, assistant(TextBlock("x")), result()])
    up = upstream(fq)

    reply = await open_(up, request(temperature=0.5, seed=1))
    assert reply.headers["x-liteaicli-ignored-params"] == "seed,temperature"
    assert reply_header_allowed("x-liteaicli-ignored-params")
    await drain(reply)

    reply = await open_(up, request())
    assert "x-liteaicli-ignored-params" not in reply.headers
    await drain(reply)


async def test_closing_the_reply_early_closes_the_sdk_generator() -> None:
    fq = FakeQuery([INIT, stream_text("He"), stream_text("llo"), result()], hang=True)
    reply = await open_(upstream(fq), request(stream=True))

    first = await reply.chunks.__anext__()
    assert first.startswith(b"data: ")
    await reply.chunks.__anext__()
    assert not fq.closed
    await reply.aclose()
    await reply.aclose()  # idempotent

    assert fq.closed
    assert fq.active == 0


async def test_cancelling_open_closes_the_sdk_generator() -> None:
    fq = FakeQuery([INIT], hang=True)
    task = asyncio.ensure_future(open_(upstream(fq), request(stream=True, tools=TOOLS)))
    await fq.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert fq.closed
