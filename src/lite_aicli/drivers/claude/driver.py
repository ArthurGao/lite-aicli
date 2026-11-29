"""The Claude driver: one chat-completions request in, one reply out (design §5).

parse -> prompt -> one SDK run -> reply. Written calls (a model that writes the transcript's
`<tool_call>` markup instead of calling a tool) are read back by the rule of llm-gateway's
`_with_written_calls`.
"""

import contextlib
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from typing import Any

from lite_aicli.drivers.base import DriverError, StreamUsage
from lite_aicli.drivers.claude.prompt import only_closing_tags, to_sdk_prompt, written_calls
from lite_aicli.drivers.claude.runner import ClaudeRunner, RunResult, TextDelta, host_tool_name
from lite_aicli.drivers.wire import (
    ChatRequest,
    ToolCall,
    ToolSpec,
    chunk,
    compact_json,
    completion,
    ignored_params,
    parse_request,
    tool_calls_wire,
    usage_chunk,
)

FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "content_filter",
    "tool_deferred": "tool_calls",
}


def openai_usage(raw: Mapping[str, Any]) -> dict[str, int]:
    """Messages-API usage -> OpenAI usage; the prompt side counts cache writes and reads."""
    prompt = sum(
        _count(raw.get(key))
        for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    completion_tokens = _count(raw.get("output_tokens"))
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt + completion_tokens,
    }


def _count(value: object) -> int:
    """A token count, or 0 for anything that is not one: a finished reply must not fail on it.

    A float with an integral value (JSON may carry 12.0) counts; a bool, a string, a negative
    number, NaN or infinity does not.
    """
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def read_back_written_calls(
    text: str, offered: Sequence[ToolSpec], new_id: Callable[[], str]
) -> tuple[str, tuple[ToolCall, ...]]:
    """(content, calls) when `text` ends with calls to offered tools only, else (text, ()).

    Text before the first call is kept as content. After each call only whitespace and closing
    tags may follow: markup that is quoted or declined in prose stays text.
    """
    names = {t.name for t in offered}
    written = written_calls(text)
    if not written:
        return text, ()
    calls: list[ToolCall] = []
    for call, after in zip(written, [*(w.start for w in written[1:]), len(text)], strict=True):
        name = host_tool_name(call.name, names)
        if name is None or call.args is None:
            return text, ()  # one bad tag keeps the whole reply as text
        if after < call.end or not only_closing_tags(text, call.end, after):
            return text, ()  # something other than closing tags follows the call
        calls.append(ToolCall(f"call_{new_id()}", name, call.args))
    return text[: written[0].start].strip(), tuple(calls)


class ClaudeDriver:
    name = "claude"
    features = frozenset({"tools", "structured", "stream"})

    def __init__(
        self,
        runner: ClaudeRunner | None = None,
        *,
        clock: Callable[[], float] = time.time,
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
    ) -> None:
        self._runner = runner or ClaudeRunner()
        self._clock = clock
        self._new_id = new_id

    def ignored(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        return ignored_params(request)

    async def complete(self, request: Mapping[str, Any]) -> dict[str, Any]:
        parsed = parse_request(request)  # raises DriverError before the SDK is touched
        run = await self._runner.run(
            to_sdk_prompt(parsed), parsed.model, schema=parsed.schema, tools=parsed.tools
        )
        text, calls, finish = self._reply(parsed, run)
        return completion(
            id=f"chatcmpl-{self._new_id()}",
            created=int(self._clock()),
            model=parsed.model,
            text=text,
            tool_calls=calls,
            finish_reason=finish,
            usage=openai_usage(run.usage),
        )

    def _reply(self, parsed: ChatRequest, run: RunResult) -> tuple[str, tuple[ToolCall, ...], str]:
        """(content, calls, finish reason) of a finished run; shared by complete and stream.

        The finish reason is "tool_calls" exactly when the reply carries calls.
        """
        if run.structured is not None:
            text = compact_json(run.structured)
        else:
            text = run.text
        calls = run.tool_calls
        if not calls and run.structured is None and parsed.tools:
            text, calls = read_back_written_calls(text, parsed.tools, self._new_id)
        if calls:
            return text, calls, "tool_calls"
        if run.stop_reason == "tool_deferred":
            if run.structured is None:
                # The run stopped for a call that is not a host call (the hook defers every
                # other tool): there is no reply to give. A fixed message, no model text.
                raise DriverError(
                    502,
                    "liteaicli_upstream_error",
                    "the run stopped for a tool call that is not one of the host's tools",
                )
            return text, calls, "stop"
        return text, calls, FINISH_REASONS.get(run.stop_reason or "", "stop")

    async def stream(
        self, request: Mapping[str, Any], *, usage: StreamUsage | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Chunks of one reply: incremental for plain text, buffered with tools or a schema.

        A DriverError from the run propagates after any chunks already sent; no final chunk
        follows a failed run. The runner's generator is closed on every exit. `usage`, when
        given, receives the run's total tokens once the run has finished (the wire output is
        the same with or without it).
        """
        parsed = parse_request(request)  # first statement: a bad request yields nothing
        reply_id = f"chatcmpl-{self._new_id()}"
        created = int(self._clock())

        def make_chunk(delta: Mapping[str, Any], finish: str | None = None) -> dict[str, Any]:
            return chunk(
                id=reply_id, created=created, model=parsed.model, delta=delta, finish_reason=finish
            )

        incremental = not parsed.tools and parsed.schema is None
        sent_text = False
        final: RunResult | None = None
        role = make_chunk({"role": "assistant", "content": ""})
        if incremental:
            yield role  # buffered replies send it only once the run has finished
        events = self._runner.events(
            to_sdk_prompt(parsed),
            parsed.model,
            schema=parsed.schema,
            tools=parsed.tools,
            partial=incremental,
        )
        async with contextlib.aclosing(events):
            async for item in events:
                if isinstance(item, TextDelta):
                    sent_text = True
                    yield make_chunk({"content": item.text})
                else:
                    final = item
        assert final is not None  # events() ends with a RunResult or raises
        run_usage = openai_usage(final.usage)
        if usage is not None:
            usage.total_tokens = run_usage["total_tokens"]
        text, calls, finish = self._reply(parsed, final)
        if not incremental:
            yield role
        if text and not sent_text:
            yield make_chunk({"content": text})
        if calls:
            yield make_chunk({"tool_calls": tool_calls_wire(calls, indexed=True)})
        yield make_chunk({}, finish)
        if parsed.include_usage:
            yield usage_chunk(id=reply_id, created=created, model=parsed.model, usage=run_usage)

    async def aclose(self) -> None:
        """Nothing to release in L0: each run owns and cleans up its own child process."""
