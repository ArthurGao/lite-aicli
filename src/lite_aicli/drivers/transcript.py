"""The text transcript of a chat and the reader of tool calls written in it, shared by every
driver that hands a CLI one text prompt (the Claude driver's SDK prompt, the headless CLIs).

Turn text is XML-escaped so a message cannot close its own turn and forge another. Tool calls and
their results are turns of the transcript (a fresh CLI run has no tool history of its own).
`written_calls` reads back calls a model wrote in that same markup. The format is ported byte for
byte from the llm-gateway implementation.
"""

import html
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any

from lite_aicli.drivers.wire import FINITE_JSON, ToolCall, ToolSpec, Turn, compact_json

REPLY_INSTRUCTION = "Reply to the final user turn. Output only the reply."


def escape(text: str) -> str:
    return html.escape(text, quote=False)


def transcript(turns: Sequence[Turn]) -> str:
    """The turns as the tagged `<conversation>` transcript (escaped; tool calls as markup)."""
    parts = ["<conversation>\n"]
    for turn in turns:
        parts.append(f'<turn role="{turn.role}"{_attributes(turn)}>')
        parts.append(_assistant_body(turn) if turn.role == "assistant" else escape(turn.text))
        parts.append("</turn>\n")
    parts.append("</conversation>")
    return "".join(parts)


def _attributes(turn: Turn) -> str:
    if turn.role != "tool":
        return ""
    attrs = {"tool_call_id": turn.tool_call_id, "name": turn.name}
    return "".join(f' {k}="{html.escape(v)}"' for k, v in attrs.items() if v is not None)


def _assistant_body(turn: Turn) -> str:
    return escape(turn.text) + "".join(_tool_call(c) for c in turn.tool_calls)


def _tool_call(call: ToolCall) -> str:
    args = compact_json(call.arguments)
    head = f'id="{html.escape(call.id)}" name="{html.escape(call.name)}"'
    return f"<tool_call {head}>{escape(args)}</tool_call>"


_WRITTEN_CALL = re.compile(r'<tool_call\b[^>]*?\bname="([^"]+)"[^>]*>')


_DECODER = FINITE_JSON  # non-finite numbers are refused: such a call has no args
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


def exact_tool_name(raw: str, offered: Collection[str]) -> str | None:
    """A written name that is one of the offered names exactly (no prefix to strip)."""
    return raw if raw in offered else None


def read_back_written_calls(
    text: str,
    offered: Sequence[ToolSpec],
    new_id: Callable[[], str],
    *,
    resolve: Callable[[str, Collection[str]], str | None] = exact_tool_name,
) -> tuple[str, tuple[ToolCall, ...]]:
    """(content, calls) when `text` ends with calls to offered tools only, else (text, ()).

    Text before the first call is kept as content. After each call only whitespace and closing
    tags may follow: markup that is quoted or declined in prose stays text. `resolve` maps a
    written name to an offered one (the Claude driver strips its MCP prefix), or None.
    """
    names = {t.name for t in offered}
    written = written_calls(text)
    if not written:
        return text, ()
    calls: list[ToolCall] = []
    for call, after in zip(written, [*(w.start for w in written[1:]), len(text)], strict=True):
        name = resolve(call.name, names)
        if name is None or call.args is None:
            return text, ()  # one bad tag keeps the whole reply as text
        if after < call.end or not only_closing_tags(text, call.end, after):
            return text, ()  # something other than closing tags follows the call
        calls.append(ToolCall(f"call_{new_id()}", name, call.args))
    return text[: written[0].start].strip(), tuple(calls)
