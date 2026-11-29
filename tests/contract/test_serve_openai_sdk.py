"""The official `openai` SDK against `liteaicli serve` on a loopback port, over fake upstreams."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import openai
import pytest

from lite_aicli.local.server import create_app
from tests.layer_fakes import SSE, Env, Feed
from tests.serve_helpers import serve_on_loopback

TOKEN = "contract-token"
MESSAGES: list[Any] = [{"role": "user", "content": "hi"}]


def chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    obj = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m1",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def completion(message: dict[str, Any], finish: str) -> bytes:
    obj = {
        "id": "r1",
        "object": "chat.completion",
        "created": 1,
        "model": "m1",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    return json.dumps(obj).encode()


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return Env(tmp_path)


@pytest.fixture
def sdk(env: Env) -> Iterator[openai.OpenAI]:
    with serve_on_loopback(
        lambda port: create_app(env.layer, port=port, local_token=TOKEN)
    ) as port:
        with openai.OpenAI(
            base_url=f"http://127.0.0.1:{port}/v1", api_key=TOKEN, max_retries=0, timeout=10
        ) as client:
            yield client


def test_a_plain_completion(env: Env, sdk: openai.OpenAI) -> None:
    env.a.feeds.append(Feed(completion({"role": "assistant", "content": "héllo"}, "stop")))
    reply = sdk.chat.completions.create(model="m1", messages=MESSAGES)
    assert reply.choices[0].message.content == "héllo"
    assert reply.choices[0].finish_reason == "stop"
    assert reply.usage is not None and reply.usage.total_tokens == 5
    [(raw, _)] = env.a.calls
    assert json.loads(raw) == {"model": "m1", "messages": MESSAGES}
    assert env.layer._active["a"] == 0


def test_a_streamed_completion_iterated_to_the_end(env: Env, sdk: openai.OpenAI) -> None:
    parts = [
        chunk({"role": "assistant", "content": ""}),
        chunk({"content": "hel"}),
        chunk({"content": "lo"}),
        chunk({}, "stop"),
        b"data: [DONE]\n\n",
    ]
    env.a.feeds.append(Feed(*parts, headers=SSE))
    stream = sdk.chat.completions.create(model="m1", messages=MESSAGES, stream=True)
    events = list(stream)
    assert "".join(e.choices[0].delta.content or "" for e in events) == "hello"
    assert [e.choices[0].finish_reason for e in events] == [None, None, None, "stop"]
    [(raw, _)] = env.a.calls
    assert json.loads(raw) == {"model": "m1", "messages": MESSAGES, "stream": True}
    # The server thread frees the slot just after the client has read the last chunk: wait
    # for it (bounded) instead of reading the count at once, which raced.
    deadline = time.monotonic() + 5
    while env.layer._active["a"] != 0 and time.monotonic() < deadline:
        threading.Event().wait(0.01)
    assert env.layer._active["a"] == 0


TOOLS: list[Any] = [
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }
]


def test_a_tool_call_reply(env: Env, sdk: openai.OpenAI) -> None:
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
    reply = sdk.chat.completions.create(model="m1", messages=MESSAGES, tools=TOOLS)
    [call] = reply.choices[0].message.tool_calls or []
    assert call.id == "call_1"
    assert call.type == "function"
    assert (call.function.name, call.function.arguments) == ("lookup", '{"q": "x"}')
    assert reply.choices[0].finish_reason == "tool_calls"
    [(raw, _)] = env.a.calls
    assert json.loads(raw)["tools"] == TOOLS


def test_a_streamed_tool_call(env: Env, sdk: openai.OpenAI) -> None:
    head: dict[str, Any] = {"index": 0, "id": "call_1", "type": "function"}
    named = {"name": "lookup", "arguments": ""}
    parts = [
        chunk(
            {
                "role": "assistant",
                "tool_calls": [{**head, "function": named}],
            }
        ),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"q": '}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": '"x"}'}}]}),
        chunk({}, "tool_calls"),
        b"data: [DONE]\n\n",
    ]
    env.a.feeds.append(Feed(*parts, headers=SSE))
    events = list(
        sdk.chat.completions.create(model="m1", messages=MESSAGES, tools=TOOLS, stream=True)
    )
    calls = [tc for e in events for tc in (e.choices[0].delta.tool_calls or [])]
    assert calls[0].id == "call_1"
    assert "".join(tc.function.arguments or "" for tc in calls if tc.function) == '{"q": "x"}'
    assert events[-1].choices[0].finish_reason == "tool_calls"


def test_models_and_a_layer_error_through_the_sdk(env: Env, sdk: openai.OpenAI) -> None:
    assert [(m.id, m.owned_by) for m in sdk.models.list()] == [
        ("m1", "a"),
        ("m2", "a"),
        ("m3", "b"),
    ]
    with pytest.raises(openai.BadRequestError) as caught:
        sdk.chat.completions.create(model="unknown", messages=MESSAGES)
    assert caught.value.status_code == 400
    assert caught.value.body == {
        "message": "no configured upstream lists the requested model",
        "type": "liteaicli_model_not_allowed",
        "param": None,
        "code": None,
    }


def test_a_wrong_token_is_an_authentication_error(env: Env, sdk: openai.OpenAI) -> None:
    with pytest.raises(openai.AuthenticationError):
        sdk.with_options(api_key="wrong").models.list()
    assert env.calls() == 0
