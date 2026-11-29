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

from lite_aicli.drivers.wire import ChatRequest, ToolCall, Turn, compact_json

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
    # The tool instruction only when tools are offered: with tool_choice "none" the history stays
    # but the model must not be told to call a tool.
    with_tools = bool(request.tools) and any(t.role == "tool" or t.tool_calls for t in turns)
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
    args = compact_json(call.arguments)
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
    end: int  # just past the JSON object in the text (just past the tag when there is none)


def written_calls(text: str) -> list[WrittenCall]:
    """Calls written as the markup `_tool_call` produces, read back (the format's one reader).

    A model sometimes imitates the transcript in its reply instead of calling a tool, possibly
    closing it with stray tags, so only the opening tag and the JSON object after it are read;
    `end` lets the caller see what follows each call.
    """
    calls: list[WrittenCall] = []
    for m in islice(_WRITTEN_CALL.finditer(text), _MAX_WRITTEN_CALLS):
        window = text[m.end() : m.end() + _MAX_ARGS_CHARS]
        body = window.lstrip()
        at = m.end() + len(window) - len(body)  # where `body` starts in the text
        args, used = _json_object(body)
        end = at + used if args is not None else m.end()
        calls.append(WrittenCall(m.start(), m.group(1), args, end))
    return calls


def _json_object(text: str) -> tuple[dict[str, Any] | None, int]:
    """(the JSON object `text` starts with, how many characters of `text` it took)."""
    # `_tool_call` escapes &, < and > in the arguments: read it unescaped first, as written second.
    unescaped, ends = _unescape_mapped(text)
    for candidate, unescaped_first in ((unescaped, True), (text, False)):
        try:
            value, used = _DECODER.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value, (ends[used - 1] if unescaped_first else used)
    return None, 0


# The character references html.unescape replaces (the pattern of CPython 3.12's html._charref).
# Each one is unescaped on its own, which is what html.unescape does, so the reader knows where in
# the original text every unescaped character came from.
_CHARREF = re.compile(r"&(#[0-9]+;?|#[xX][0-9a-fA-F]+;?|[^\t\n\f <&#;]{1,32};?)")


def _unescape_mapped(text: str) -> tuple[str, list[int]]:
    """html.unescape(text), and for each of its characters the index just past its source."""
    out: list[str] = []
    ends: list[int] = []
    pos = 0
    for m in _CHARREF.finditer(text):
        out.append(text[pos : m.start()])
        ends.extend(range(pos + 1, m.start() + 1))
        piece = html.unescape(m.group(0))
        out.append(piece)
        ends.extend([m.end()] * len(piece))
        pos = m.end()
    out.append(text[pos:])
    ends.extend(range(pos + 1, len(text) + 1))
    return "".join(out), ends
