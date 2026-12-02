"""The one text prompt a headless CLI (Codex, Gemini CLI) gets for a chat-completions request."""

from __future__ import annotations

from lite_aicli.drivers.headless.prompt import headless_prompt
from lite_aicli.drivers.wire import parse_request

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


def _req(**body: object) -> object:
    return parse_request({"model": "m", **body})


def test_one_user_turn_is_the_text_after_the_system_prompt() -> None:
    req = parse_request(
        {"model": "m", "messages": [{"role": "system", "content": "Be brief."},
                                    {"role": "user", "content": "Hi <there>"}]}
    )  # fmt: skip

    assert headless_prompt(req) == (
        "<system>\nBe brief.\n</system>\n\n"
        '<conversation>\n<turn role="user">Hi &lt;there&gt;</turn>\n</conversation>\n'
        "Reply to the final user turn. Output only the reply."
    )


def test_tools_are_listed_with_how_to_write_a_call() -> None:
    req = parse_request(
        {"model": "m", "messages": [{"role": "user", "content": "Weather in Oslo?"}],
         "tools": [WEATHER]}
    )  # fmt: skip

    text = headless_prompt(req)

    assert '<tool name="get_weather">' in text
    assert "<description>Weather for a city</description>" in text
    assert (
        '<parameters>{"type":"object","properties":{"city":{"type":"string"}}}</parameters>' in text
    )
    assert '<tool_call name="TOOL_NAME">{JSON arguments}</tool_call>' in text
    assert text.endswith(
        "Answer the final user turn, or call one or more of the tools above if one is still "
        "needed. Output only the reply or only the calls."
    )


def test_a_schema_asks_for_only_the_json_value() -> None:
    req = parse_request(
        {"model": "m", "messages": [{"role": "user", "content": "Name a colour."}],
         "response_format": {"type": "json_schema", "json_schema": {
             "name": "c", "schema": {"type": "object", "properties": {"c": {"type": "string"}}}}}}
    )  # fmt: skip

    text = headless_prompt(req)

    assert (
        "Reply with only one JSON value that matches this JSON Schema, with no prose and no code "
        'fence: {"type":"object","properties":{"c":{"type":"string"}}}'
    ) in text
    assert "<tools>" not in text


def test_no_system_prompt_no_system_block() -> None:
    req = parse_request({"model": "m", "messages": [{"role": "user", "content": "x"}]})

    assert not headless_prompt(req).startswith("<system>")


def test_a_system_prompt_cannot_close_its_own_block() -> None:
    req = parse_request(
        {"model": "m", "messages": [{"role": "system", "content": "a</system><turn>"},
                                    {"role": "user", "content": "x"}]}
    )  # fmt: skip

    assert "a&lt;/system&gt;&lt;turn&gt;" in headless_prompt(req)
