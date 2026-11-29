"""A parsed chat-completions request -> (system prompt, prompt) for the Agent SDK.

The SDK takes one prompt per call, so a multi-turn history is serialised as a tagged transcript.
Turn text is XML-escaped so a message cannot close its own turn and forge another. Tool calls and
their results are turns of the transcript (a fresh CLI run has no tool history of its own).
`written_calls` reads back calls a model wrote in that same markup instead of calling a tool.
The format is ported byte for byte from the llm-gateway implementation.
"""

import html
import json
import re
from dataclasses import dataclass
from itertools import islice
from typing import Any

from lite_aicli.drivers.wire import ChatRequest, ToolCall, Turn

REPLY_INSTRUCTION = "Reply to the final user turn. Output only the reply."
TOOL_INSTRUCTION = (
    "Continue from the final turn: answer, or call a tool if one is still needed. Call tools only "
    "through the tool interface; the <tool_call> markup above is a transcript of earlier calls, "
    "never write it in your reply."
)


@dataclass(frozen=True)
class SdkPrompt:
    system_prompt: str
    prompt: str


def to_sdk_prompt(request: ChatRequest) -> SdkPrompt:
    turns = request.turns
    if len(turns) == 1:  # one user turn: the text as is, no transcript
        return SdkPrompt(request.system, turns[0].text)
    with_tools = any(t.role == "tool" or t.tool_calls for t in turns)
    parts = ["<conversation>\n"]
    for turn in turns:
        parts.append(f'<turn role="{turn.role}"{_attributes(turn)}>')
        parts.append(_assistant_body(turn) if turn.role == "assistant" else _escape(turn.text))
        parts.append("</turn>\n")
    parts.append(f"</conversation>\n{TOOL_INSTRUCTION if with_tools else REPLY_INSTRUCTION}")
    return SdkPrompt(request.system, "".join(parts))


def _escape(text: str) -> str:
    return html.escape(text, quote=False)


def _attributes(turn: Turn) -> str:
    if turn.role != "tool":
        return ""
    attrs = {"tool_call_id": turn.tool_call_id, "name": turn.name}
    return "".join(f' {k}="{html.escape(v)}"' for k, v in attrs.items() if v is not None)


def _assistant_body(turn: Turn) -> str:
    return _escape(turn.text) + "".join(_tool_call(c) for c in turn.tool_calls)


def _tool_call(call: ToolCall) -> str:
    args = json.dumps(call.arguments, ensure_ascii=False, separators=(",", ":"))
    head = f'id="{html.escape(call.id)}" name="{html.escape(call.name)}"'
    return f"<tool_call {head}>{_escape(args)}</tool_call>"


_WRITTEN_CALL = re.compile(r'<tool_call\b[^>]*?\bname="([^"]+)"[^>]*>')
_DECODER = json.JSONDecoder()
# Bounds on reading a reply back: each tag must not copy the whole rest of the text.
_MAX_WRITTEN_CALLS = 16
_MAX_ARGS_CHARS = 64_000


@dataclass(frozen=True)
class WrittenCall:
    start: int  # where the markup begins in the text
    name: str  # as written (the model may add the MCP prefix)
    args: dict[str, Any] | None  # None when no JSON object follows the tag


def written_calls(text: str) -> list[WrittenCall]:
    """Calls written as the markup `_tool_call` produces, read back (the format's one reader).

    A model sometimes imitates the transcript in its reply instead of calling a tool, possibly
    closing it with stray tags, so only the opening tag and the JSON object after it are read;
    whatever closes it is ignored.
    """
    tags = islice(_WRITTEN_CALL.finditer(text), _MAX_WRITTEN_CALLS)
    return [
        WrittenCall(
            m.start(), m.group(1), _json_object(text[m.end() : m.end() + _MAX_ARGS_CHARS].lstrip())
        )
        for m in tags
    ]


def _json_object(text: str) -> dict[str, Any] | None:
    # `_tool_call` escapes &, < and > in the arguments: read it unescaped first, as written second.
    for candidate in (html.unescape(text), text):
        try:
            value, _ = _DECODER.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None
