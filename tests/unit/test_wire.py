"""Tests for the chat-completions wire: request parsing and reply builders."""

from __future__ import annotations

import json
from typing import Any

import pytest

from lite_aicli.drivers.base import DriverError
from lite_aicli.drivers.wire import (
    IGNORABLE,
    ChatRequest,
    ToolCall,
    ToolSpec,
    Turn,
    chunk,
    compact_json,
    completion,
    ignored_params,
    parse_request,
    tool_calls_wire,
    usage_chunk,
)

USER = {"role": "user", "content": "hi"}
SECRET = "TOP-SECRET-PAYLOAD-9137"
FN = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}


def req(**extra: Any) -> dict[str, Any]:
    return {"model": "m", "messages": [USER], **extra}


def fails(body: dict[str, Any], status_type: str, field: str) -> DriverError:
    with pytest.raises(DriverError) as e:
        parse_request(body)
    assert (e.value.status, e.value.type) == (400, status_type)
    assert field in e.value.message
    return e.value


def call(cid: str, name: str, arguments: str) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


# --- the brief's examples -------------------------------------------------------------------


def test_parse_plain_request() -> None:
    r = parse_request(
        {
            "model": "m",
            "messages": [
                {"role": "system", "content": "S1"},
                {"role": "developer", "content": "S2"},
                {"role": "user", "content": "hi"},
            ],
        }
    )
    assert r == ChatRequest(
        model="m",
        system="S1\n\nS2",
        turns=(Turn("user", "hi"),),
        tools=(),
        schema=None,
        stream=False,
        include_usage=False,
    )


def test_tool_history_round_trip() -> None:
    r = parse_request(
        {
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [call("c1", "get_weather", '{"city":"上海"}')],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "22C"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "d",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        }
    )
    assert r.turns[1] == Turn("assistant", "", (ToolCall("c1", "get_weather", {"city": "上海"}),))
    assert r.turns[2] == Turn("tool", "22C", (), "c1", "get_weather")
    assert r.tools == (ToolSpec("get_weather", "d", {"type": "object"}),)


def test_ignored_params_are_sorted_and_include_a_forced_tool_choice() -> None:
    assert ignored_params(
        {"max_tokens": 100, "temperature": 0.2, "top_p": None, "tool_choice": "required"}
    ) == ("max_tokens", "temperature", "tool_choice")
    assert ignored_params({"tool_choice": "auto"}) == ()


def test_ignored_params_names_the_reasoning_and_service_settings() -> None:
    assert ignored_params({"reasoning_effort": "high", "max_tokens": 5}) == (
        "max_tokens",
        "reasoning_effort",
    )
    assert {"reasoning_effort", "verbosity", "prediction", "web_search_options",
            "service_tier"} <= IGNORABLE  # fmt: skip


def test_ignored_params_names_a_forced_function_and_every_ignorable() -> None:
    forced = {"type": "function", "function": {"name": "f"}}
    assert ignored_params({"tool_choice": forced}) == ("tool_choice",)
    assert ignored_params({k: 1 for k in IGNORABLE}) == tuple(sorted(IGNORABLE))


def test_completion_with_tool_calls_has_null_content_and_string_arguments() -> None:
    body = completion(
        id="chatcmpl-1",
        created=7,
        model="m",
        text="",
        tool_calls=[ToolCall("c1", "f", {"a": 1})],
        finish_reason="tool_calls",
        usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    )
    assert body["choices"][0]["message"] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a":1}'}}
        ],
    }
    assert body == {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 7,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": body["choices"][0]["message"],
                "finish_reason": "tool_calls",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


# --- table rows: model / messages -----------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"messages": [USER]}, "model"),
        ({"model": "", "messages": [USER]}, "model"),
        ({"model": 3, "messages": [USER]}, "model"),
        ({"model": "m"}, "messages"),
        ({"model": "m", "messages": []}, "messages"),
        ({"model": "m", "messages": "hi"}, "messages"),
    ],
)
def test_row_model_or_messages_missing_or_malformed(body: dict[str, Any], field: str) -> None:
    fails(body, "invalid_request_error", field)


def test_row_role_outside_the_five_is_invalid() -> None:
    fails(
        {"model": "m", "messages": [USER, {"role": "function", "content": "x"}]},
        "invalid_request_error",
        "messages[1].role",
    )


def test_row_content_string_is_used_as_is() -> None:
    r = parse_request({"model": "m", "messages": [{"role": "user", "content": "  a\nb "}]})
    assert r.turns == (Turn("user", "  a\nb "),)


def test_row_content_text_parts_are_joined_with_newline() -> None:
    parts = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    r = parse_request(
        {
            "model": "m",
            "messages": [{"role": "system", "content": parts}, {"role": "user", "content": parts}],
        }
    )
    assert r.system == "one\ntwo"
    assert r.turns == (Turn("user", "one\ntwo"),)


@pytest.mark.parametrize("part_type", ["image_url", "input_audio", "file"])
def test_row_content_non_text_part_is_unsupported_and_named(part_type: str) -> None:
    body = {
        "model": "m",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "x"}, {"type": part_type}]}
        ],
    }
    fails(body, "liteaicli_unsupported_feature", part_type)


def test_row_assistant_null_content_with_tool_calls_is_empty_text() -> None:
    r = parse_request(
        {
            "model": "m",
            "messages": [
                USER,
                {"role": "assistant", "content": None, "tool_calls": [call("c1", "f", "{}")]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
            ],
        }
    )
    assert r.turns[1] == Turn("assistant", "", (ToolCall("c1", "f", {}),))


@pytest.mark.parametrize(
    "arguments",
    [
        "not json",
        "[1, 2]",
        '"s"',
        "3",
        "null",
        '{"x":NaN}',
        '{"x":Infinity}',
        '{"x":-Infinity}',
        '{"x":1e999}',
        '{"a":[{"b":-1e999}]}',
        '{"a":{"b":[NaN]}}',
    ],
)
def test_row_tool_call_arguments_not_a_json_object(arguments: str) -> None:
    body = {
        "model": "m",
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [call("c1", "f", arguments)]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
    }
    fails(body, "invalid_request_error", "messages[1].tool_calls[0].function.arguments")


def test_row_tool_message_without_tool_call_id() -> None:
    body = {"model": "m", "messages": [USER, {"role": "tool", "content": "x"}]}
    fails(body, "invalid_request_error", "messages[1].tool_call_id")


def test_row_tool_message_name_is_none_when_no_earlier_call_has_the_id() -> None:
    r = parse_request(
        {"model": "m", "messages": [USER, {"role": "tool", "tool_call_id": "zz", "content": "x"}]}
    )
    assert r.turns[1] == Turn("tool", "x", (), "zz", None)


def test_row_no_user_turn() -> None:
    e = fails(
        {"model": "m", "messages": [{"role": "system", "content": "s"}]},
        "invalid_request_error",
        "at least one user message",
    )
    assert e.status == 400


def test_row_last_message_assistant_is_prefill() -> None:
    body = {"model": "m", "messages": [USER, {"role": "assistant", "content": "Sure,"}]}
    fails(body, "liteaicli_unsupported_feature", "messages[1]")


# --- table rows: tools / tool_choice / response_format --------------------------------------


def test_row_tool_type_not_function_is_unsupported() -> None:
    fails(
        req(tools=[FN, {"type": "custom", "function": {"name": "g"}}]),
        "liteaicli_unsupported_feature",
        "tools[1].type",
    )


def test_row_tool_parameters_default() -> None:
    r = parse_request(req(tools=[{"type": "function", "function": {"name": "f"}}]))
    assert r.tools == (ToolSpec("f", "", {"type": "object", "properties": {}}),)


def test_row_tool_choice_none_drops_the_tools() -> None:
    assert parse_request(req(tools=[FN], tool_choice="none")).tools == ()


@pytest.mark.parametrize(
    "choice", ["auto", "required", {"type": "function", "function": {"name": "f"}}]
)
def test_row_tool_choice_auto_required_or_named_keeps_the_tools(choice: Any) -> None:
    assert parse_request(req(tools=[FN], tool_choice=choice)).tools == (ToolSpec("f", "d", {}),)


def test_row_response_format_absent_or_text_has_no_schema() -> None:
    assert parse_request(req()).schema is None
    assert parse_request(req(response_format={"type": "text"})).schema is None


def test_row_response_format_json_schema_gives_the_schema() -> None:
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    rf = {"type": "json_schema", "json_schema": {"name": "n", "schema": schema}}
    assert parse_request(req(response_format=rf)).schema == schema


def test_row_response_format_json_schema_without_schema_is_invalid() -> None:
    fails(
        req(response_format={"type": "json_schema", "json_schema": {"name": "n"}}),
        "invalid_request_error",
        "response_format.json_schema.schema",
    )


def test_row_response_format_json_object_is_unsupported() -> None:
    fails(
        req(response_format={"type": "json_object"}),
        "liteaicli_unsupported_feature",
        "response_format.type",
    )


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"n": 2}, "n"),
        ({"logprobs": True}, "logprobs"),
        ({"audio": {"voice": "x"}}, "audio"),
        ({"modalities": ["text", "audio"]}, "modalities"),
        ({"functions": [{"name": "f"}]}, "functions"),
        ({"function_call": "auto"}, "function_call"),
    ],
)
def test_row_unsupported_top_level_fields(extra: dict[str, Any], field: str) -> None:
    fails(req(**extra), "liteaicli_unsupported_feature", field)


@pytest.mark.parametrize(
    "extra", [{"n": 1}, {"logprobs": False}, {"modalities": ["text"]}, {"n": None}]
)
def test_row_supported_values_of_guarded_fields_pass(extra: dict[str, Any]) -> None:
    assert parse_request(req(**extra)).turns == (Turn("user", "hi"),)


def test_row_unknown_top_level_keys_are_ignored() -> None:
    r = parse_request(req(store=True, metadata={"a": "b"}, user="u", brand_new_field=[1]))
    assert r.turns == (Turn("user", "hi"),)


def test_stream_and_include_usage_are_read() -> None:
    r = parse_request(req(stream=True, stream_options={"include_usage": True}))
    assert (r.stream, r.include_usage) == (True, True)
    r = parse_request(req(stream=True))
    assert (r.stream, r.include_usage) == (True, False)


def test_error_message_never_contains_caller_text() -> None:
    bodies: list[dict[str, Any]] = [
        {"model": "m", "messages": [{"role": SECRET, "content": SECRET}]},
        {
            "model": "m",
            "messages": [{"role": "user", "content": [{"type": SECRET, "text": SECRET}]}],
        },
        {
            "model": "m",
            "messages": [
                USER,
                {"role": "assistant", "content": SECRET, "tool_calls": [call("c", "f", SECRET)]},
            ],
        },
        {"model": "m", "messages": [USER, {"role": "assistant", "content": SECRET}]},
        req(tools=[{"type": SECRET, "function": {"name": SECRET}}]),
        req(response_format={"type": SECRET}),
        req(response_format={"type": "json_schema", "json_schema": {"name": SECRET}}),
    ]
    for body in bodies:
        with pytest.raises(DriverError) as e:
            parse_request(body)
        assert SECRET not in e.value.message
        assert SECRET not in json.dumps(e.value.body())


# --- reply builders -------------------------------------------------------------------------

USAGE = {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}


@pytest.mark.parametrize("text", ["hello", ""])
def test_completion_text_only_has_no_tool_calls_key(text: str) -> None:
    body = completion(
        id="i", created=1, model="m", text=text, tool_calls=[], finish_reason="stop", usage=USAGE
    )
    assert body["choices"][0] == {
        "index": 0,
        "message": {"role": "assistant", "content": text},
        "finish_reason": "stop",
        "logprobs": None,
    }
    assert body["usage"] == USAGE


def test_compact_json_has_no_spaces_and_keeps_non_ascii() -> None:
    assert compact_json({"city": "奥斯陆", "n": [1, {"a": None}]}) == (
        '{"city":"奥斯陆","n":[1,{"a":null}]}'
    )


def test_completion_text_and_tool_calls_keeps_both() -> None:
    body = completion(
        id="i",
        created=1,
        model="m",
        text="thinking",
        tool_calls=[ToolCall("c", "f", {})],
        finish_reason="tool_calls",
        usage=USAGE,
    )
    msg = body["choices"][0]["message"]
    assert msg["content"] == "thinking"
    assert msg["tool_calls"][0]["function"]["arguments"] == "{}"


def test_chunk_shape() -> None:
    assert chunk(id="i", created=1, model="m", delta={"content": "x"}) == {
        "id": "i",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [
            {"index": 0, "delta": {"content": "x"}, "finish_reason": None, "logprobs": None}
        ],
    }
    done = chunk(id="i", created=1, model="m", delta={}, finish_reason="stop")
    assert done["choices"][0]["finish_reason"] == "stop"
    assert done["choices"][0]["delta"] == {}


def test_usage_chunk_has_no_choices() -> None:
    assert usage_chunk(id="i", created=1, model="m", usage=USAGE) == {
        "id": "i",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [],
        "usage": USAGE,
    }


def test_tool_calls_wire_compact_json_keeps_non_ascii_and_indexes_on_request() -> None:
    calls = [ToolCall("c1", "f", {"city": "上海", "n": [1, 2]}), ToolCall("c2", "g", {})]
    plain = tool_calls_wire(calls, indexed=False)
    assert plain[0] == {
        "id": "c1",
        "type": "function",
        "function": {"name": "f", "arguments": '{"city":"上海","n":[1,2]}'},
    }
    assert all("index" not in c for c in plain)
    indexed = tool_calls_wire(calls, indexed=True)
    assert [c["index"] for c in indexed] == [0, 1]
    assert indexed[1]["function"]["arguments"] == "{}"


@pytest.mark.parametrize(
    "arguments", ["[" * 200000, '{"a":' * 200000], ids=["deep-array", "deep-object"]
)
def test_deeply_nested_tool_call_arguments_are_a_400_not_a_recursion_error(arguments: str) -> None:
    body = {
        "model": "m",
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [call("c1", "f", arguments)]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
    }
    fails(body, "invalid_request_error", "messages[1].tool_calls[0].function.arguments")


# --- tool names (they reach the CLI's --allowedTools, where , and ( ) are delimiters) ---------


def tool(name: Any, **fn: Any) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, **fn}}


@pytest.mark.parametrize(
    "name", ["a,Bash(x)", "f(x)", "a b", "", "x" * 65, "ä", "a.b", "a:b", 3, None]
)
def test_a_tool_name_outside_the_pattern_is_a_400_that_does_not_echo_it(name: Any) -> None:
    error = fails(req(tools=[FN, tool(name)]), "invalid_request_error", "tools[1].function.name")
    if isinstance(name, str) and name:
        assert name not in error.message


def test_a_duplicate_tool_name_is_a_400() -> None:
    error = fails(req(tools=[FN, tool("g"), tool("f")]), "invalid_request_error", "tools[2]")
    assert error.message == "tools[2].function.name: must be unique"


def test_a_valid_name_with_dash_and_underscore_and_64_characters_is_kept() -> None:
    names = ["get-weather_2", "x" * 64]
    r = parse_request(req(tools=[tool(n) for n in names]))
    assert [t.name for t in r.tools] == names


def test_a_null_description_is_empty() -> None:
    r = parse_request(req(tools=[tool("f", description=None)]))
    assert r.tools == (ToolSpec("f", "", {"type": "object", "properties": {}}),)


@pytest.mark.parametrize("name", ["a,Bash(x)", "a b", "x" * 65])
def test_a_history_call_name_outside_the_pattern_is_a_400(name: str) -> None:
    body = {
        "model": "m",
        "messages": [USER, {"role": "assistant", "content": None, "tool_calls": [
            call("c1", "f", "{}"), call("c2", name, "{}")]}, USER],
    }  # fmt: skip
    error = fails(body, "invalid_request_error", "messages[1].tool_calls[1].function.name")
    assert name not in error.message


# --- structure errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "field"),
    [
        (
            {"model": "m", "messages": [USER, {"role": "assistant", "tool_calls": "x"}, USER]},
            "messages[1].tool_calls: must be a list",
        ),
        (
            {"model": "m", "messages": [USER, {"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": "f", "arguments": "{}"}}]}, USER]},
            "messages[1].tool_calls[0].id: must be a non-empty string",
        ),
        (req(tools="x"), "tools: must be a list"),
        (req(tools={"a": 1}), "tools: must be a list"),
        ({"model": "m", "messages": [USER, "hi"]}, "messages[1]: must be an object"),
    ],
    ids=["tool-calls-not-a-list", "call-without-id", "tools-a-string", "tools-an-object",
         "message-not-an-object"],
)  # fmt: skip
def test_structure_errors_name_the_field(body: dict[str, Any], field: str) -> None:
    error = fails(body, "invalid_request_error", field)
    assert error.message == field


# --- the request itself -------------------------------------------------------------------------


@pytest.mark.parametrize("body", [[], "x", None, 3])
def test_a_request_that_is_not_an_object_is_a_400(body: Any) -> None:
    error = fails(body, "invalid_request_error", "request")
    assert error.message == "request: must be an object"


@pytest.mark.parametrize("body", [[], "x", None, 3])
def test_ignored_params_of_a_request_that_is_not_an_object_is_empty(body: Any) -> None:
    assert ignored_params(body) == ()


@pytest.mark.parametrize("kind", [["object", "null"], "string", None, 3])
def test_tool_parameters_whose_type_is_not_object_are_a_400(kind: Any) -> None:
    bad = tool("f", parameters={"type": kind, "properties": {}})
    error = fails(req(tools=[bad]), "invalid_request_error", "tools[0].function.parameters.type")
    assert error.message == "tools[0].function.parameters.type: must be 'object'"


def test_tool_parameters_without_a_type_are_accepted() -> None:
    schema = {"properties": {"a": {"type": "string"}}}
    assert parse_request(req(tools=[tool("f", parameters=schema)])).tools == (
        ToolSpec("f", "", schema),
    )


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_compact_json_refuses_non_finite_numbers(bad: float) -> None:
    with pytest.raises(ValueError):
        compact_json({"a": [bad]})
