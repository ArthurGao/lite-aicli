"""ClaudeDriver.complete: whole replies. The SDK is faked (tests/fakes.py); no process starts."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from claude_agent_sdk import TextBlock, ToolUseBlock

from lite_aicli.drivers.base import DriverError
from lite_aicli.drivers.claude.driver import FINISH_REASONS, ClaudeDriver, openai_usage
from lite_aicli.drivers.claude.runner import ClaudeRunner
from tests.fakes import FakeQuery, RecordingTransport, assistant, init_message, result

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
