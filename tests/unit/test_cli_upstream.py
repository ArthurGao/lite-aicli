"""CliUpstream over the Claude driver on the fake SDK (tests/fakes.py); no process starts."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal

import pytest
from claude_agent_sdk import TextBlock

from lite_aicli.drivers.base import StreamUsage
from lite_aicli.drivers.claude.driver import ClaudeDriver
from lite_aicli.drivers.claude.runner import ClaudeRunner
from lite_aicli.upstreams.base import ReportedUsage, Upstream, UpstreamReply, reply_header_allowed
from lite_aicli.upstreams.cli import CliUpstream
from lite_aicli.upstreams.config import CliUpstreamConfig
from lite_aicli.upstreams.errors import ConfigError, UpstreamLost
from tests.fakes import (
    FakeQuery,
    RecordingTransport,
    assistant,
    init_message,
    message_delta,
    message_start,
    result,
    stream_text,
)

INIT = init_message("none")
# Offering a tool makes a stream buffered: the run finishes before the first chunk, so a failure
# of the run is still a reply (a plain-text stream's role chunk is held until its first content).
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
        [INIT, stream_text("He"), stream_text("llo 你好"), assistant(TextBlock("Hello")), result()]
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
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
        return b"data: " + text.encode() + b"\n\n"

    assert chunks == [
        line({"role": "assistant", "content": ""}),
        line({"content": "He"}),
        line({"content": "llo 你好"}),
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

    async def stream(
        self, request: Mapping[str, Any], *, usage: StreamUsage | None = None
    ) -> AsyncIterator[dict[str, Any]]:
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


class _Scripted:
    """A driver whose stream, complete and construction behave as the test says."""

    name = "fake"
    features: frozenset[str] = frozenset()

    def __init__(self, items: list[Any], *, raises_at_call: bool = False, closable: bool = True):
        self.items = items
        self.raises_at_call = raises_at_call
        self.closable = closable

    def ignored(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        return ()

    async def complete(self, request: Mapping[str, Any]) -> dict[str, Any]:
        return {"x": float("inf")}

    def stream(self, request: Mapping[str, Any], *, usage: StreamUsage | None = None) -> Any:
        if self.raises_at_call:
            raise RuntimeError("secret")
        items = self.items

        async def gen() -> AsyncIterator[dict[str, Any]]:
            for item in items:
                yield item

        if self.closable:
            return gen()

        class NoClose:
            def __aiter__(self) -> Any:
                return self

            def __init__(self) -> None:
                self.it = gen()

            async def __anext__(self) -> dict[str, Any]:
                return await self.it.__anext__()

        return NoClose()

    async def aclose(self) -> None:
        return None


async def test_a_non_finite_number_in_a_whole_reply_is_a_502_reply() -> None:
    reply = await open_(CliUpstream(CONFIG, driver=_Scripted([])), request())

    assert reply.status == 502
    body = json.loads(b"".join(await drain(reply)))
    assert body["error"]["type"] == "liteaicli_upstream_error"


async def test_a_non_finite_number_in_the_first_chunk_is_a_502_reply() -> None:
    up = CliUpstream(CONFIG, driver=_Scripted([{"x": float("inf")}]))
    reply = await open_(up, request(stream=True))

    assert reply.status == 502
    assert json.loads(b"".join(await drain(reply)))["error"]["type"] == "liteaicli_upstream_error"


async def test_a_non_finite_number_in_a_later_chunk_is_upstream_lost() -> None:
    up = CliUpstream(CONFIG, driver=_Scripted([{"x": 1}, {"x": float("nan")}]))
    reply = await open_(up, request(stream=True))

    with pytest.raises(UpstreamLost) as raised:
        _ = [c async for c in reply.chunks]

    assert "ValueError" in raised.value.message


async def test_a_stream_that_ends_before_its_first_chunk_is_a_502_reply() -> None:
    reply = await open_(CliUpstream(CONFIG, driver=_Scripted([])), request(stream=True))

    assert reply.status == 502
    raw = b"".join(await drain(reply))
    assert json.loads(raw)["error"]["type"] == "liteaicli_upstream_error"
    assert b"[DONE]" not in raw


async def test_a_driver_raising_when_stream_is_called_is_a_502_reply() -> None:
    up = CliUpstream(CONFIG, driver=_Scripted([], raises_at_call=True))
    reply = await open_(up, request(stream=True))

    assert reply.status == 502
    assert b"secret" not in b"".join(await drain(reply))


async def test_a_stream_without_aclose_is_still_served_and_closed_safely() -> None:
    up = CliUpstream(CONFIG, driver=_Scripted([{"a": 1}], closable=False))
    reply = await open_(up, request(stream=True))

    assert await drain(reply) == [b'data: {"a":1}\n\n', b"data: [DONE]\n\n"]
    await reply.aclose()


def _refusing_import(
    monkeypatch: pytest.MonkeyPatch, error: ImportError, module: str = "lite_aicli.drivers.claude"
) -> None:
    import builtins

    real = builtins.__import__

    def refuse(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(module):
            raise error
        return real(name, *args, **kwargs)

    for mod in [m for m in sys.modules if m.startswith("lite_aicli.drivers.claude")]:
        monkeypatch.delitem(sys.modules, mod)
    monkeypatch.setattr(builtins, "__import__", refuse)


def test_a_missing_claude_extra_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ModuleNotFoundError(
        "No module named 'claude_agent_sdk' secret", name="claude_agent_sdk"
    )
    _refusing_import(monkeypatch, error)

    with pytest.raises(ConfigError) as raised:
        CliUpstream(CONFIG)

    assert raised.value.key == "upstreams.sub.driver"
    assert "lite-aicli[claude]" in str(raised.value)
    assert "secret" not in str(raised.value)


def test_another_import_failure_propagates_as_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ImportError("cannot import name 'x'", name="lite_aicli.drivers.claude.runner")
    _refusing_import(monkeypatch, error)

    with pytest.raises(ImportError) as raised:
        CliUpstream(CONFIG)

    assert raised.value is error
    assert not isinstance(raised.value, ConfigError)


async def test_a_stream_reports_the_runs_total_out_of_band() -> None:
    fq = FakeQuery([INIT, stream_text("He"), assistant(TextBlock("He")), result()])
    reply = await open_(upstream(fq), request(stream=True))
    assert reply.usage is not None
    assert reply.usage() == ReportedUsage(None, final=False)  # no partial usage event yet
    chunks = await drain(reply)
    assert reply.usage() == ReportedUsage(15, final=True)
    assert b"usage" not in b"".join(chunks)  # the wire is unchanged: no usage chunk was asked for


@pytest.mark.parametrize(
    ("script", "status", "type_"),
    [
        ([INIT, assistant(error="rate_limit")], 429, "liteaicli_upstream_quota"),
        ([init_message("ANTHROPIC_API_KEY"), result()], 502, "liteaicli_api_billing"),
    ],
    ids=["quota", "billing-lock"],
)
async def test_a_plain_text_stream_failing_before_its_first_token_is_a_status_reply(
    script: list[Any], status: int, type_: str
) -> None:
    """A5: the role chunk is held until the first content, so the failure is still a reply."""
    fq = FakeQuery(script)
    reply = await open_(upstream(fq), request(stream=True))
    assert (reply.status, reply.headers) == (status, {"content-type": "application/json"})
    raw = b"".join(await drain(reply))
    assert json.loads(raw)["error"]["type"] == type_
    assert b"[DONE]" not in raw
    assert fq.closed


async def test_the_held_role_chunk_is_sent_first_and_on_its_own() -> None:
    fq = FakeQuery([INIT, stream_text("He"), assistant(TextBlock("He")), result()], hang=True)
    reply = await open_(upstream(fq), request(stream=True))
    assert reply.status == 200
    first = await reply.chunks.__anext__()
    assert json.loads(first[len(b"data: ") :])["choices"][0]["delta"] == {
        "role": "assistant",
        "content": "",
    }
    second = await reply.chunks.__anext__()
    assert json.loads(second[len(b"data: ") :])["choices"][0]["delta"] == {"content": "He"}
    await reply.aclose()


def test_the_runner_gets_max_concurrency_and_timeout_s_from_the_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B4 (M6)."""
    from lite_aicli.drivers.claude import runner as runner_module

    made: list[runner_module.RunnerOptions] = []

    class Recording(ClaudeRunner):
        def __init__(self, options: runner_module.RunnerOptions) -> None:
            made.append(options)
            super().__init__(options, query=FakeQuery([]), transport_factory=RecordingTransport)

    monkeypatch.setattr(runner_module, "ClaudeRunner", Recording)
    cfg = CliUpstreamConfig(
        name="sub", driver="claude", models=("m",), max_concurrency=3, timeout_s=12.5
    )
    CliUpstream(cfg)
    [options] = made
    assert (options.max_concurrency, options.timeout_s) == (3, 12.5)


async def test_partial_usage_events_keep_the_reported_usage_current() -> None:
    """I-2: message_start gives the prompt side, message_delta the cumulative output."""
    fq = FakeQuery(
        [
            INIT,
            message_start(input_tokens=10, cache_read_input_tokens=100, output_tokens=1),
            stream_text("He"),
            message_delta(output_tokens=5),
            message_delta(output_tokens=9),
            message_start(input_tokens=20, cache_creation_input_tokens=7, output_tokens=1),
        ],
        hang=True,
    )
    reply = await open_(upstream(fq), request(stream=True))
    assert reply.usage is not None
    await reply.chunks.__anext__()  # the role chunk
    await reply.chunks.__anext__()  # "He": message_start was read before it
    assert reply.usage() == ReportedUsage(111, final=False)
    task = asyncio.ensure_future(reply.chunks.__anext__())  # the run reads on, then hangs
    for _ in range(100):
        await asyncio.sleep(0)
    assert reply.usage() == ReportedUsage(119 + 28, final=False)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await reply.aclose()


async def test_the_final_result_overwrites_the_partial_usage() -> None:
    fq = FakeQuery(
        [
            INIT,
            message_start(input_tokens=10, cache_read_input_tokens=19_000),
            stream_text("He"),
            assistant(TextBlock("He")),
            result(usage={"input_tokens": 30, "output_tokens": 12}),
        ]
    )
    reply = await open_(upstream(fq), request(stream=True))
    assert reply.usage is not None
    await drain(reply)
    assert reply.usage() == ReportedUsage(42, final=True)


@pytest.mark.parametrize("driver", ["codex", "gemini"])
def test_a_headless_driver_is_built_for_its_name(driver: Literal["codex", "gemini"]) -> None:
    from lite_aicli.drivers.headless.driver import HeadlessDriver

    up = CliUpstream(CliUpstreamConfig(name="x", driver=driver, models=("m",), timeout_s=9.0))

    assert isinstance(up._driver, HeadlessDriver)
    assert up._driver.name == driver
    assert up.features == frozenset({"tools", "structured", "stream"})
