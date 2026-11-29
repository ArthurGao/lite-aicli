"""A parsed chat-completions request -> (system prompt, prompt) for the Agent SDK.

The SDK takes one prompt per call, so a multi-turn history is serialised as a tagged transcript.
Turn text is XML-escaped so a message cannot close its own turn and forge another. Tool calls and
their results are turns of the transcript (a fresh CLI run has no tool history of its own).
`written_calls` reads back calls a model wrote in that same markup instead of calling a tool.
The format is ported byte for byte from the llm-gateway implementation.
"""

import html
import json
import math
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


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e999 overflows to infinity
        raise ValueError(f"{text} is not a finite number")
    return value


# NaN, Infinity, -Infinity and overflowing floats are not JSON numbers a call may carry: the hooks
# refuse them, so such a call has no args.
_DECODER = json.JSONDecoder(parse_constant=_refuse_constant, parse_float=_finite_float)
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
    `end` lets the caller see what follows each call (`only_closing_tags`).

    The JSON is parsed from the text as written, so `end` is exact, and then its strings are
    unescaped: `_tool_call` escapes arguments with html.escape(quote=False), which touches only
    &, < and >, never a JSON syntax character, so escaped arguments are valid JSON of the same
    shape. An entity is never JSON syntax here.
    """
    calls: list[WrittenCall] = []
    for m in islice(_WRITTEN_CALL.finditer(text), _MAX_WRITTEN_CALLS):
        window = text[m.end() : m.end() + _MAX_ARGS_CHARS]
        body = window.lstrip(ASCII_WHITESPACE)
        at = m.end() + len(window) - len(body)  # where `body` starts in the text
        args, end = None, m.end()
        try:
            value, used = _DECODER.raw_decode(body)
            if isinstance(value, dict):
                args, end = _unescaped(value), at + used
        except (ValueError, RecursionError):  # bad JSON or a non-finite number; deep nesting
            pass
        calls.append(WrittenCall(m.start(), m.group(1), args, end))
    return calls


def _unescaped(value: Any) -> Any:
    """`value` with every string in it, dict keys included, HTML-unescaped."""
    if isinstance(value, str):
        return html.unescape(value)
    if isinstance(value, list):
        return [_unescaped(v) for v in value]
    if isinstance(value, dict):
        return {html.unescape(k): _unescaped(v) for k, v in value.items()}
    return value


# What counts as whitespace around written calls: ASCII only, so a non-breaking or other Unicode
# space is text (and prose after a call keeps the reply as text). The one definition, used both
# before a call's JSON and in `only_closing_tags`.
ASCII_WHITESPACE = " \t\r\n"
_SPACE = "[ \t\r\n]"
# Whitespace and closing tags (`</tool_call>`, `</parameter>`, `</invoke>`, ...).
_CLOSING = re.compile(rf"(?:{_SPACE}|</[A-Za-z_][A-Za-z0-9_:.-]*{_SPACE}*>)*")


def only_closing_tags(text: str, start: int, end: int | None = None) -> bool:
    """Whether text[start:end] is nothing but ASCII whitespace and closing tags."""
    return _CLOSING.fullmatch(text, start, len(text) if end is None else end) is not None
