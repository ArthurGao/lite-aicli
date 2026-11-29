"""The Claude driver: one chat-completions request in, one reply out (design §5).

parse -> prompt -> one SDK run -> reply. Written calls (a model that writes the transcript's
`<tool_call>` markup instead of calling a tool) are read back by the rule of llm-gateway's
`_with_written_calls`.
"""

import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from lite_aicli.drivers.claude.prompt import to_sdk_prompt, written_calls
from lite_aicli.drivers.claude.runner import TOOL_PREFIX, ClaudeRunner
from lite_aicli.drivers.wire import ToolCall, ToolSpec, completion, ignored_params, parse_request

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
        int(raw.get(key) or 0)
        for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    completion_tokens = int(raw.get("output_tokens") or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt + completion_tokens,
    }


def read_back_written_calls(
    text: str, offered: Sequence[ToolSpec], new_id: Callable[[], str]
) -> tuple[str, tuple[ToolCall, ...]]:
    """(content, calls) when `text` writes calls to offered tools only, else (text, ())."""
    names = {t.name for t in offered}
    written = written_calls(text)
    calls: list[ToolCall] = []
    for call in written:
        name = call.name.removeprefix(TOOL_PREFIX)
        if name not in names or call.args is None:
            return text, ()  # one bad tag keeps the whole reply as text
        calls.append(ToolCall(f"call_{new_id()}", name, call.args))
    if not calls:
        return text, ()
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
        reply_id = f"chatcmpl-{self._new_id()}"
        if run.structured is not None:
            text = json.dumps(run.structured, ensure_ascii=False, separators=(",", ":"))
        else:
            text = run.text
        calls = run.tool_calls
        finish = FINISH_REASONS.get(run.stop_reason or "", "stop")
        if not calls and run.structured is None and parsed.tools:
            text, calls = read_back_written_calls(text, parsed.tools, self._new_id)
            if calls:
                finish = "tool_calls"
        return completion(
            id=reply_id,
            created=int(self._clock()),
            model=parsed.model,
            text=text,
            tool_calls=calls,
            finish_reason=finish,
            usage=openai_usage(run.usage),
        )

    async def aclose(self) -> None:
        """Nothing to release in L0: each run owns and cleans up its own child process."""
