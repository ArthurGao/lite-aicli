"""The real `claude` CLI through `Local` and `liteaicli serve` (design §14 L2 and the L0 / L1
checklists).

Every test is marked `live` and needs `LITEAICLI_LIVE=1`; the marker test also needs
`LITEAICLI_LIVE_MARKERS=1` and `LITEAICLI_MARKER_DIR` (see its docstring).
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from lite_aicli.local.library import Local
from lite_aicli.upstreams.config import parse
from lite_aicli.upstreams.layer import Upstreams
from lite_aicli.upstreams.log import read_tail
from lite_aicli.upstreams.usage import UsageStore, estimate_tokens

pytestmark = pytest.mark.live

MODEL = "claude-haiku-5-5"
CONFIG: dict[str, Any] = {
    "upstreams": {
        "claude": {
            "kind": "cli",
            "driver": "claude",
            "models": [MODEL],
            "max_concurrency": 2,
            "timeout_s": 180,
        }
    },
    "limits": {"daily_requests": 50, "daily_tokens": 500_000},
}
COUNT_PROMPT = "Count from one to twenty in words, separated by commas, and nothing else."
WEATHER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def user(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


def today_tokens(state: Path) -> int:
    return UsageStore(state, lambda: datetime.now().astimezone()).today().tokens


@pytest.fixture
def state(tmp_path: Path) -> Path:
    return tmp_path / "state"


@pytest.fixture
async def local(state: Path) -> AsyncIterator[Local]:
    aicli = Local(Upstreams(parse(CONFIG), state_dir=state))
    try:
        yield aicli
    finally:
        await aicli.aclose()


def content_of(chunks: list[dict[str, Any]]) -> list[str]:
    return [
        c["choices"][0]["delta"]["content"]
        for c in chunks
        if c.get("choices") and c["choices"][0].get("delta", {}).get("content")
    ]


async def test_text(local: Local) -> None:
    reply = await local.chat_completions(
        {"model": MODEL, "messages": user("Reply with exactly the word: pong")}
    )
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "pong" in choice["message"]["content"].lower()
    print("\ntext usage:", reply.get("usage"))


async def test_a_call_leaves_no_claude_code_session(local: Local) -> None:
    """Claude Code would save the run as a session under ~/.claude/projects/<the call's temporary
    cwd>/, with the whole prompt and reply; the driver turns that off (rule 15)."""
    projects = Path.home() / ".claude" / "projects"

    def sessions() -> set[str]:
        if not projects.is_dir():
            return set()
        return {p.name for p in projects.iterdir() if "liteaicli-claude-" in p.name}

    before = sessions()
    reply = await local.chat_completions(
        {"model": MODEL, "messages": user("Reply with exactly the word: pong")}
    )
    assert "pong" in reply["choices"][0]["message"]["content"].lower()
    assert sessions() - before == set()


async def test_a_tool_call_is_handed_back_and_not_run(local: Local) -> None:
    reply = await local.chat_completions(
        {
            "model": MODEL,
            "messages": user("What is the weather in Paris? Use the tool."),
            "tools": [WEATHER_TOOL],
        }
    )
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["get_weather"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}


async def test_structured_output(local: Local) -> None:
    schema = {
        "type": "object",
        "properties": {"capital": {"type": "string"}, "country": {"type": "string"}},
        "required": ["capital", "country"],
        "additionalProperties": False,
    }
    reply = await local.chat_completions(
        {
            "model": MODEL,
            "messages": user("Name the capital of France."),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "capital", "schema": schema},
            },
        }
    )
    parsed = json.loads(reply["choices"][0]["message"]["content"])
    assert parsed["capital"].lower() == "paris"
    assert set(parsed) == {"capital", "country"}


async def test_a_stream_carries_more_than_one_content_delta(local: Local) -> None:
    chunks = [
        c
        async for c in local.chat_completions_stream(
            {"model": MODEL, "messages": user(COUNT_PROMPT)}
        )
    ]
    deltas = content_of(chunks)
    assert len(deltas) > 1, deltas
    assert "twenty" in "".join(deltas).lower()
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    print(f"\nstream: {len(deltas)} content deltas")


async def test_reported_tokens_against_the_estimate(local: Local, state: Path) -> None:
    """The same prompt three ways; prints reported totals against the layer's estimate (§15)."""
    request = {"model": MODEL, "messages": user(COUNT_PROMPT)}
    body = len(json.dumps(request).encode())

    before = today_tokens(state)
    reply = await local.chat_completions(request)
    counted = today_tokens(state) - before
    reported = reply["usage"]["total_tokens"]
    reply_bytes = len(json.dumps(reply).encode())
    print(
        f"\nnon-streamed: reported {reported}, counted {counted}, "
        f"estimate {estimate_tokens(body + reply_bytes)} (body + reply bytes / 3)"
    )

    before = today_tokens(state)
    chunks = [c async for c in local.chat_completions_stream(request)]
    text = "".join(content_of(chunks))
    print(
        f"streamed: counted {today_tokens(state) - before}, "
        f"estimate {estimate_tokens(body + len(text.encode()))} (body + content bytes / 3), "
        f"usage in stream {[c['usage'] for c in chunks if c.get('usage')]}"
    )

    before = today_tokens(state)
    with_usage = {**request, "stream_options": {"include_usage": True}}
    chunks = [c async for c in local.chat_completions_stream(with_usage)]
    usage = [c["usage"] for c in chunks if c.get("usage")]
    assert usage, "include_usage asked for a final usage chunk"
    print(
        f"streamed with include_usage: reported {usage[-1]}, counted {today_tokens(state) - before}"
    )
    print("log tail:", [(e.status, e.tokens, e.tokens_estimated) for e in read_tail(state, 3)])


async def test_an_early_close_counts_at_least_the_prompt_side(local: Local, state: Path) -> None:
    request = {"model": MODEL, "messages": user(COUNT_PROMPT)}
    reply = await local.chat_completions(request)
    prompt_side = reply["usage"]["prompt_tokens"]

    before = today_tokens(state)
    async with aclosing(local.chat_completions_stream(request)) as stream:
        async for chunk in stream:
            if content_of([chunk]):
                break
    counted = today_tokens(state) - before
    print(f"\nearly close: counted {counted}, the same prompt's prompt_tokens {prompt_side}")
    # The CLI adds context of its own that varies by a few tokens from run to run (measured
    # 2026-11-30: 638, 643, 645 for the same prompt), so the reference run's prompt side is
    # matched within 5 %. The point is that the run's real prompt side is counted, not the
    # byte estimate (~100 here).
    assert counted >= prompt_side * 0.95


@pytest.fixture
def served(state: Path) -> Iterator[str]:
    from lite_aicli.local.server import create_app
    from tests.serve_helpers import serve_on_loopback

    upstreams = Upstreams(parse(CONFIG), state_dir=state)
    token = "live-test-token"
    with serve_on_loopback(
        lambda port: create_app(upstreams, port=port, local_token=token)
    ) as port:
        yield f"http://127.0.0.1:{port}/v1"


def test_serve_with_the_official_openai_sdk(served: str, state: Path) -> None:
    import openai

    with openai.OpenAI(base_url=served, api_key="live-test-token", max_retries=0) as client:
        completion = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "Reply with exactly the word: pong"}]
        )
    assert "pong" in (completion.choices[0].message.content or "").lower()
    assert UsageStore(state, lambda: datetime.now().astimezone()).today().requests == 1


@pytest.mark.skipif(
    os.environ.get("LITEAICLI_LIVE_MARKERS") != "1",
    reason="needs the owner's marker hook and MCP server, installed by hand "
    "(LITEAICLI_LIVE_MARKERS=1)",
)
async def test_user_level_hooks_and_mcp_servers_are_not_loaded(local: Local) -> None:
    """The owner installs, in their user settings, a hook and an MCP server that each write a
    marker file into `LITEAICLI_MARKER_DIR` when loaded (and a plugin dir via
    `CLAUDE_CODE_PLUGIN_DIRS`). A call through the driver must leave that directory unchanged."""
    marker_dir = Path(os.environ["LITEAICLI_MARKER_DIR"])
    assert marker_dir.is_dir(), f"{marker_dir} is not a directory"

    def listing() -> dict[str, int]:
        return {p.name: p.stat().st_mtime_ns for p in marker_dir.iterdir()}

    before = listing()
    reply = await local.chat_completions(
        {"model": MODEL, "messages": user("Reply with exactly the word: pong")}
    )
    assert "pong" in reply["choices"][0]["message"]["content"].lower()
    assert listing() == before, "a user-level hook, MCP server or plugin was loaded"
