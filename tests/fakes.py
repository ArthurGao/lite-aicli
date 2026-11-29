"""Fakes for the Agent SDK: a scripted `query()` and builders of real SDK message objects.

Field names checked against the installed claude-agent-sdk 0.2.174 dataclasses.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from typing import Any

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    Message,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
)

from lite_aicli.drivers.claude.runner import ScrubbedEnvTransport

ContentBlock = TextBlock | ToolUseBlock


class FakeQuery:
    """Stands in for `claude_agent_sdk.query`: records each call and yields scripted messages.

    `closed` is set in the generator's `finally`, so it is True only once the generator was
    exhausted, closed (`aclose()`) or cancelled. `hang=True` waits forever after the messages,
    like a CLI that never finishes; `delay` waits before the first message; `raises` is raised
    when the fake is iterated, after the call is recorded and before anything is yielded.
    """

    def __init__(
        self,
        messages: Sequence[Message],
        *,
        hang: bool = False,
        delay: float = 0,
        raises: BaseException | None = None,
    ):
        self.messages = tuple(messages)
        self.hang = hang
        self.delay = delay
        self.raises = raises
        self.calls: list[dict[str, Any]] = []
        self.started = anyio.Event()
        self.closed = False
        self.active = 0
        self.peak = 0

    @property
    def prompt(self) -> Any:
        return self.calls[-1]["prompt"]

    @property
    def options(self) -> ClaudeAgentOptions:
        options: ClaudeAgentOptions = self.calls[-1]["options"]
        return options

    @property
    def transport(self) -> Any:
        return self.calls[-1]["transport"]

    async def __call__(self, **kwargs: Any) -> AsyncGenerator[Message, None]:
        self.calls.append(kwargs)
        self.active += 1
        self.peak = max(self.peak, self.active)
        self.started.set()
        try:
            if self.raises is not None:
                raise self.raises
            await anyio.sleep(self.delay)
            for message in self.messages:
                yield message
            if self.hang:
                await anyio.sleep_forever()
        finally:
            self.active -= 1
            self.closed = True


class RecordingTransport(ScrubbedEnvTransport):
    """The production transport, recording what the runner built it from (never connected)."""

    made: list[RecordingTransport] = []  # noqa: RUF012 - a per-test log, cleared by a fixture

    def __init__(self, prompt: str, options: ClaudeAgentOptions) -> None:
        super().__init__(prompt, options)
        self.prompt = prompt
        self.options = options
        RecordingTransport.made.append(self)


def tool_use(id_: str, city: str, name: str = "mcp__client__get_weather") -> ToolUseBlock:
    return ToolUseBlock(id=id_, name=name, input={"city": city})


def init_message(api_key_source: str | None = "none") -> SystemMessage:
    """The CLI's first message; `None` leaves the apiKeySource field out."""
    data = {} if api_key_source is None else {"apiKeySource": api_key_source}
    return SystemMessage(subtype="init", data=data)


def assistant(*blocks: ContentBlock, error: Any = None) -> AssistantMessage:
    return AssistantMessage(content=list(blocks), model="claude-test", error=error)


def result(
    *,
    stop_reason: str | None = "end_turn",
    usage: dict[str, Any] | None = None,
    structured: Any = None,
    is_error: bool = False,
    subtype: str = "success",
    api_error_status: int | None = None,
    text: str | None = None,
) -> ResultMessage:
    return ResultMessage(
        subtype=subtype,
        duration_ms=1,
        duration_api_ms=1,
        is_error=is_error,
        num_turns=1,
        session_id="s",
        stop_reason=stop_reason,
        usage=usage if usage is not None else {"input_tokens": 12, "output_tokens": 3},
        result=text,
        structured_output=structured,
        api_error_status=api_error_status,
    )


def stream_text(text: str) -> StreamEvent:
    """A partial-message event carrying one text delta, as the CLI emits it."""
    event = {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": text},
    }
    return StreamEvent(uuid="u", session_id="s", event=event)


def message_start(**usage: int) -> StreamEvent:
    """The partial event that opens one API message; its usage holds the prompt side."""
    event = {
        "type": "message_start",
        "message": {"id": "msg_1", "type": "message", "role": "assistant", "usage": usage},
    }
    return StreamEvent(uuid="u", session_id="s", event=event)


def message_delta(**usage: int) -> StreamEvent:
    """The partial event near a message's end; `output_tokens` is cumulative for the message."""
    event = {"type": "message_delta", "delta": {"stop_reason": None}, "usage": usage}
    return StreamEvent(uuid="u", session_id="s", event=event)
