"""ClaudeDriver.complete: whole replies. The SDK is faked (tests/fakes.py); no process starts."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
from claude_agent_sdk import TextBlock, ToolUseBlock

from lite_aicli.drivers.base import Driver, DriverError
from lite_aicli.drivers.claude.driver import FINISH_REASONS, ClaudeDriver, openai_usage
from lite_aicli.drivers.claude.runner import ClaudeRunner
from tests.fakes import (
    FakeQuery,
    RecordingTransport,
    assistant,
    init_message,
    result,
    stream_text,
)

INIT = init_message("none")
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
SCHEMA = {"type": "object", "properties": {"title": {"type": "string"}, "n": {"type": "integer"}}}


@pytest.fixture(autouse=True)
def _fresh_transport_log() -> Iterator[None]:
    RecordingTransport.made.clear()
    yield
    RecordingTransport.made.clear()


def make(fq: FakeQuery) -> ClaudeDriver:
    runner = ClaudeRunner(query=fq, transport_factory=RecordingTransport)
    return ClaudeDriver(runner, clock=lambda: 7.9, new_id=lambda: "abc")


def request(**extra: Any) -> dict[str, Any]:
    return {"model": "m", "messages": [{"role": "user", "content": "hi"}], **extra}


def message_of(body: dict[str, Any]) -> dict[str, Any]:
    message: dict[str, Any] = body["choices"][0]["message"]
    return message


async def test_plain_reply_is_an_exact_chat_completion() -> None:
    usage = {
        "input_tokens": 3,
        "cache_read_input_tokens": 10,
        "cache_creation_input_tokens": 2,
        "output_tokens": 5,
    }
    fq = FakeQuery(
        [INIT, assistant(TextBlock("Hello")), result(stop_reason="end_turn", usage=usage)]
    )

    body = await make(fq).complete(request())

    assert body == {
        "id": "chatcmpl-abc",
        "object": "chat.completion",
        "created": 7,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello"},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 15, "completion_tokens": 5, "total_tokens": 20},
    }


async def test_a_tool_call_is_handed_back() -> None:
    call = ToolUseBlock(id="t1", name="mcp__client__get_weather", input={"city": "NYC"})
    fq = FakeQuery([INIT, assistant(call), result(stop_reason="tool_deferred")])

    body = await make(fq).complete(request(tools=[WEATHER_TOOL]))

    assert message_of(body) == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "t1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
            }
        ],
    }
    assert body["choices"][0]["finish_reason"] == "tool_calls"


async def test_structured_reply_is_compact_json_and_the_schema_reaches_the_sdk() -> None:
    fq = FakeQuery([INIT, result(structured={"title": "大纲", "n": 2}, text="ignored")])
    rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}

    body = await make(fq).complete(request(response_format=rf))

    assert message_of(body)["content"] == '{"title":"大纲","n":2}'
    assert fq.options.output_format == {"type": "json_schema", "schema": SCHEMA}


async def test_a_call_written_as_text_is_read_back() -> None:
    text = (
        "Sure.\n\n"
        '<tool_call name="mcp__client__get_weather">{"city":"NYC"}</tool_call>\nand then more'
    )
    fq = FakeQuery([INIT, assistant(TextBlock(text)), result(stop_reason="end_turn")])

    body = await make(fq).complete(request(tools=[WEATHER_TOOL]))

    assert message_of(body) == {
        "role": "assistant",
        "content": "Sure.",
        "tool_calls": [
            {
                "id": "call_abc",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
            }
        ],
    }
    assert body["choices"][0]["finish_reason"] == "tool_calls"


async def test_markup_copied_with_an_id_and_html_escaping_is_read_too() -> None:
    text = '<tool_call id="t9" name="get_weather">{"city":"a &lt;1&gt;"}</tool_call>'
    fq = FakeQuery([INIT, assistant(TextBlock(text)), result()])

    body = await make(fq).complete(request(tools=[WEATHER_TOOL]))

    message = message_of(body)
    assert message["content"] is None
    assert [c["function"] for c in message["tool_calls"]] == [
        {"name": "get_weather", "arguments": '{"city":"a <1>"}'}
    ]


async def test_written_markup_for_an_unoffered_tool_stays_text() -> None:
    text = 'Example: <tool_call name="delete_everything">{}</tool_call>'
    fq = FakeQuery([INIT, assistant(TextBlock(text)), result()])

    body = await make(fq).complete(request(tools=[WEATHER_TOOL]))

    assert message_of(body) == {"role": "assistant", "content": text}
    assert body["choices"][0]["finish_reason"] == "stop"


async def test_written_markup_is_text_when_no_tools_were_offered() -> None:
    text = '<tool_call name="get_weather">{"city":"NYC"}</tool_call>'
    fq = FakeQuery([INIT, assistant(TextBlock(text)), result()])

    body = await make(fq).complete(request())

    assert message_of(body) == {"role": "assistant", "content": text}


async def test_an_empty_reply_is_empty_content_and_stop() -> None:
    fq = FakeQuery([INIT, result(stop_reason=None)])

    body = await make(fq).complete(request())

    assert message_of(body) == {"role": "assistant", "content": ""}
    assert body["choices"][0]["finish_reason"] == "stop"


async def test_tool_choice_none_offers_no_tools() -> None:
    fq = FakeQuery([INIT, assistant(TextBlock("ok")), result()])

    await make(fq).complete(request(tools=[WEATHER_TOOL], tool_choice="none"))

    assert fq.options.mcp_servers == {}


@pytest.mark.parametrize(
    ("stop", "finish"), [*FINISH_REASONS.items(), (None, "stop"), ("new_thing", "stop")]
)
async def test_finish_reasons(stop: str | None, finish: str) -> None:
    fq = FakeQuery([INIT, assistant(TextBlock("x")), result(stop_reason=stop)])

    body = await make(fq).complete(request())

    assert body["choices"][0]["finish_reason"] == finish


def test_openai_usage_counts_missing_fields_as_zero() -> None:
    assert openai_usage({}) == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert openai_usage({"input_tokens": 1, "output_tokens": 2}) == {
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }


def test_ignored_lists_what_the_cli_cannot_apply() -> None:
    driver = make(FakeQuery([]))

    assert driver.ignored({"max_tokens": 9, "tool_choice": "required"}) == (
        "max_tokens",
        "tool_choice",
    )


async def test_a_bad_request_is_a_400_and_the_sdk_is_never_called() -> None:
    fq = FakeQuery([INIT, result()])

    with pytest.raises(DriverError) as raised:
        await make(fq).complete({"model": "m", "messages": []})

    assert raised.value.status == 400
    assert fq.calls == []


STREAM_USAGE = {"input_tokens": 12, "output_tokens": 8}


async def collect(driver: ClaudeDriver, req: dict[str, Any]) -> list[dict[str, Any]]:
    return [c async for c in driver.stream(req)]


def deltas(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [c["choices"][0]["delta"] for c in chunks if c["choices"]]


def test_the_claude_driver_is_a_driver() -> None:
    d: Driver = make(FakeQuery([]))
    assert d.name == "claude"


async def test_incremental_stream_is_exact() -> None:
    fq = FakeQuery(
        [
            INIT,
            stream_text("He"),
            stream_text("llo"),
            assistant(TextBlock("Hello")),
            result(stop_reason="end_turn", usage=STREAM_USAGE),
        ]
    )

    chunks = await collect(make(fq), request(stream=True, stream_options={"include_usage": True}))

    assert fq.options.include_partial_messages is True
    assert deltas(chunks) == [
        {"role": "assistant", "content": ""},
        {"content": "He"},
        {"content": "llo"},
        {},
    ]
    assert chunks[3]["choices"][0]["finish_reason"] == "stop"
    assert [c["choices"][0]["finish_reason"] for c in chunks[:3]] == [None, None, None]
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"] == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    assert len(chunks) == 5
    assert {c["id"] for c in chunks} == {"chatcmpl-abc"}
    assert {c["created"] for c in chunks} == {7}
    assert {c["model"] for c in chunks} == {"m"}
    assert fq.closed


async def test_no_usage_chunk_unless_asked() -> None:
    fq = FakeQuery([INIT, stream_text("Hi"), assistant(TextBlock("Hi")), result()])

    chunks = await collect(make(fq), request(stream=True))

    assert deltas(chunks) == [{"role": "assistant", "content": ""}, {"content": "Hi"}, {}]
    assert len(chunks) == 3
    assert all("usage" not in c for c in chunks)


async def test_text_without_deltas_is_sent_once() -> None:
    fq = FakeQuery([INIT, assistant(TextBlock("Hello")), result()])

    chunks = await collect(make(fq), request(stream=True))

    assert deltas(chunks) == [{"role": "assistant", "content": ""}, {"content": "Hello"}, {}]


async def test_stream_with_tools_is_buffered_and_carries_indexed_tool_calls() -> None:
    call = ToolUseBlock(id="t1", name="mcp__client__get_weather", input={"city": "NYC"})
    fq = FakeQuery([INIT, assistant(call), result(stop_reason="tool_deferred", usage=STREAM_USAGE)])

    chunks = await collect(
        make(fq),
        request(tools=[WEATHER_TOOL], stream=True, stream_options={"include_usage": True}),
    )

    assert fq.options.include_partial_messages is False
    assert deltas(chunks) == [
        {"role": "assistant", "content": ""},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                }
            ]
        },
        {},
    ]
    assert chunks[2]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[3]["usage"]["total_tokens"] == 20
    assert len(chunks) == 4


async def test_stream_with_tools_reads_back_written_calls_and_keeps_the_text() -> None:
    text = 'Sure. <tool_call name="mcp__client__get_weather">{"city":"NYC"}</tool_call>'
    fq = FakeQuery([INIT, assistant(TextBlock(text)), result()])

    chunks = await collect(make(fq), request(tools=[WEATHER_TOOL], stream=True))

    assert deltas(chunks) == [
        {"role": "assistant", "content": ""},
        {"content": "Sure."},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_abc",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                }
            ]
        },
        {},
    ]
    assert chunks[3]["choices"][0]["finish_reason"] == "tool_calls"


async def test_stream_with_a_schema_is_buffered() -> None:
    fq = FakeQuery([INIT, result(structured={"title": "t", "n": 2})])
    rf = {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA}}

    chunks = await collect(make(fq), request(response_format=rf, stream=True))

    assert fq.options.include_partial_messages is False
    assert deltas(chunks) == [
        {"role": "assistant", "content": ""},
        {"content": '{"title":"t","n":2}'},
        {},
    ]
    assert chunks[2]["choices"][0]["finish_reason"] == "stop"


async def test_a_bad_request_raises_before_any_chunk() -> None:
    fq = FakeQuery([INIT, result()])

    gen = make(fq).stream({"model": "m", "messages": []})
    with pytest.raises(DriverError) as raised:
        await gen.__anext__()

    assert raised.value.status == 400
    assert fq.calls == []


async def test_a_failure_mid_stream_raises_after_the_chunks_and_sends_no_final_chunk() -> None:
    fq = FakeQuery([INIT, stream_text("He"), assistant(error="rate_limit")])
    seen: list[dict[str, Any]] = []

    with pytest.raises(DriverError) as raised:
        async for c in make(fq).stream(request(stream=True)):
            seen.append(c)

    assert raised.value.status == 429
    assert deltas(seen) == [{"role": "assistant", "content": ""}, {"content": "He"}]
    assert all(c["choices"][0]["finish_reason"] is None for c in seen)
    assert fq.closed


async def test_a_failure_before_any_chunk_raises_and_closes_the_sdk_generator() -> None:
    fq = FakeQuery([INIT, assistant(error="rate_limit")])

    with pytest.raises(DriverError) as raised:
        await collect(make(fq), request(stream=True))

    assert raised.value.status == 429
    assert fq.closed


async def test_closing_the_stream_closes_the_sdk_generator() -> None:
    fq = FakeQuery([INIT, stream_text("He"), stream_text("llo"), result()], hang=True)
    gen = make(fq).stream(request(stream=True))

    first = await gen.__anext__()
    assert first["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    await gen.__anext__()  # "He"
    assert not fq.closed
    await gen.aclose()

    assert fq.closed
    assert fq.active == 0


async def test_cancelling_the_consumer_closes_the_sdk_generator() -> None:
    fq = FakeQuery([INIT, stream_text("He")], hang=True)
    driver = make(fq)
    got: list[dict[str, Any]] = []

    async def consume() -> None:
        async for c in driver.stream(request(stream=True)):
            got.append(c)

    task = asyncio.create_task(consume())
    for _ in range(200):
        if len(got) == 2:
            break
        await asyncio.sleep(0.005)
    assert deltas(got) == [{"role": "assistant", "content": ""}, {"content": "He"}]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fq.closed
    assert fq.active == 0


async def test_closing_a_buffered_stream_before_the_reply_closes_the_sdk_generator() -> None:
    fq = FakeQuery([INIT], hang=True)
    gen = make(fq).stream(request(tools=[WEATHER_TOOL], stream=True))
    task = asyncio.create_task(gen.__anext__())
    await fq.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fq.closed
