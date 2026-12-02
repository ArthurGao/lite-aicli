"""Chat-completions wire: request parsing into neutral types and reply builders (stdlib only).

Error messages name the offending field and never quote caller text.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from lite_aicli.drivers.base import DriverError

INVALID = "invalid_request_error"
UNSUPPORTED = "liteaicli_unsupported_feature"

IGNORABLE: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "seed",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "parallel_tool_calls",
        "reasoning_effort",
        "verbosity",
        "prediction",
        "web_search_options",
        "service_tier",
    }
)

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,39}")
# A function name as the Chat Completions API allows it. Names reach the CLI's --allowedTools,
# where commas and parentheses are delimiters, so nothing else may pass.
_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_NAME_RULE = "must be 1-64 letters, digits, '_' or '-'"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Turn:
    role: Literal["user", "assistant", "tool"]
    text: str
    tool_calls: tuple[ToolCall, ...] = ()  # assistant only
    tool_call_id: str | None = None  # tool only
    name: str | None = None  # tool only: resolved from the matching earlier call


@dataclass(frozen=True)
class ChatRequest:
    model: str
    system: str  # system + developer messages, joined with "\n\n"
    turns: tuple[Turn, ...]
    tools: tuple[ToolSpec, ...]  # () when tool_choice == "none"
    schema: dict[str, Any] | None  # response_format.json_schema.schema
    stream: bool
    include_usage: bool  # stream_options.include_usage


def _bad(field: str, what: str) -> DriverError:
    return DriverError(400, INVALID, f"{field}: {what}")


def _unsupported(field: str) -> DriverError:
    return DriverError(400, UNSUPPORTED, f"{field} is not supported by this driver")


def _content(value: Any, field: str, *, nullable: bool) -> str:
    if isinstance(value, str):
        return value
    if value is None and nullable:
        return ""
    if not isinstance(value, list):
        raise _bad(field, "must be a string or a list of parts")
    texts: list[str] = []
    for i, part in enumerate(value):
        if not isinstance(part, Mapping):
            raise _bad(f"{field}[{i}]", "must be an object")
        kind = part.get("type")
        if kind != "text":
            # Only a plain identifier may be echoed; anything else is caller text.
            named = kind if isinstance(kind, str) and _IDENTIFIER.fullmatch(kind) else "unknown"
            raise _unsupported(f"{field}[{i}] content part '{named}'")
        text = part.get("text")
        if not isinstance(text, str):
            raise _bad(f"{field}[{i}].text", "must be a string")
        texts.append(text)
    return "\n".join(texts)


def _refuse_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e999 overflows to infinity
        raise ValueError(f"{text} is not a finite number")
    return value


# The one JSON reader for tool-call arguments (here and in the Claude prompt module): NaN,
# Infinity, -Infinity and overflowing floats are not values a call may carry, and compact_json
# could not write them back.
FINITE_JSON = json.JSONDecoder(parse_constant=_refuse_constant, parse_float=_finite_float)


def _tool_calls(raw: Any, field: str) -> tuple[ToolCall, ...]:
    if not isinstance(raw, list):
        raise _bad(field, "must be a list")
    calls: list[ToolCall] = []
    for i, item in enumerate(raw):
        at = f"{field}[{i}]"
        fn = item.get("function") if isinstance(item, Mapping) else None
        if not isinstance(item, Mapping) or not isinstance(fn, Mapping):
            raise _bad(at, "must be a function call object")
        cid, name, args = item.get("id"), fn.get("name"), fn.get("arguments")
        if not isinstance(cid, str) or not cid:
            raise _bad(f"{at}.id", "must be a non-empty string")
        if not isinstance(name, str) or not _FUNCTION_NAME.fullmatch(name):
            raise _bad(f"{at}.function.name", _NAME_RULE)
        try:
            parsed = FINITE_JSON.decode(args) if isinstance(args, str) else None
        except (ValueError, RecursionError):  # deep nesting raises RecursionError
            parsed = None
        if not isinstance(parsed, dict):
            raise _bad(f"{at}.function.arguments", "must be a JSON object encoded as a string")
        calls.append(ToolCall(cid, name, parsed))
    return tuple(calls)


def _tools(raw: Any) -> tuple[ToolSpec, ...]:
    if not isinstance(raw, list):
        raise _bad("tools", "must be a list")
    specs: list[ToolSpec] = []
    for i, item in enumerate(raw):
        if not isinstance(item, Mapping) or item.get("type") != "function":
            raise _unsupported(f"tools[{i}].type (only 'function' tools)")
        fn = item.get("function")
        name = fn.get("name") if isinstance(fn, Mapping) else None
        if not isinstance(fn, Mapping) or not isinstance(name, str):
            raise _bad(f"tools[{i}].function.name", "must be a non-empty string")
        if not _FUNCTION_NAME.fullmatch(name):
            raise _bad(f"tools[{i}].function.name", _NAME_RULE)
        if any(s.name == name for s in specs):
            raise _bad(f"tools[{i}].function.name", "must be unique")
        description = fn.get("description")
        if description is None:
            description = ""
        parameters = fn.get("parameters")
        if parameters is None:
            parameters = {"type": "object", "properties": {}}
        if not isinstance(description, str):
            raise _bad(f"tools[{i}].function.description", "must be a string")
        if not isinstance(parameters, Mapping):
            raise _bad(f"tools[{i}].function.parameters", "must be an object")
        # Function parameters are an object schema; any other `type` would make the SDK read the
        # dict as a {param: type} map. Without `type` the runner adds "object".
        if "type" in parameters and parameters["type"] != "object":
            raise _bad(f"tools[{i}].function.parameters.type", "must be 'object'")
        specs.append(ToolSpec(name, description, dict(parameters)))
    return tuple(specs)


def _schema(rf: Any) -> dict[str, Any] | None:
    if rf is None:
        return None
    if not isinstance(rf, Mapping):
        raise _bad("response_format", "must be an object")
    kind = rf.get("type")
    if kind is None or kind == "text":
        return None
    if kind == "json_object":
        raise _unsupported("response_format.type 'json_object' (use json_schema)")
    if kind != "json_schema":
        raise _bad("response_format.type", "must be 'text' or 'json_schema'")
    js = rf.get("json_schema")
    schema = js.get("schema") if isinstance(js, Mapping) else None
    if not isinstance(schema, Mapping):
        raise _bad("response_format.json_schema.schema", "must be an object")
    return dict(schema)


def _check_unsupported_fields(body: Mapping[str, Any]) -> None:
    if body.get("n") is not None and body["n"] != 1:
        raise _unsupported("n (only one choice)")
    if body.get("logprobs"):
        raise _unsupported("logprobs")
    for key in ("audio", "functions", "function_call"):
        if body.get(key) is not None:
            raise _unsupported(key)
    if body.get("modalities") is not None and body["modalities"] != ["text"]:
        raise _unsupported("modalities")


def parse_request(body: Mapping[str, Any]) -> ChatRequest:
    if not isinstance(body, Mapping):  # a JSON body may be any value
        raise _bad("request", "must be an object")
    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _bad("model", "must be a non-empty string")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _bad("messages", "must be a non-empty list")
    _check_unsupported_fields(body)

    system: list[str] = []
    turns: list[Turn] = []
    call_names: dict[str, str] = {}
    for i, msg in enumerate(messages):
        at = f"messages[{i}]"
        if not isinstance(msg, Mapping):
            raise _bad(at, "must be an object")
        role = msg.get("role")
        if role in ("system", "developer"):
            system.append(_content(msg.get("content"), f"{at}.content", nullable=False))
        elif role == "user":
            turns.append(
                Turn("user", _content(msg.get("content"), f"{at}.content", nullable=False))
            )
        elif role == "assistant":
            calls = (
                _tool_calls(msg["tool_calls"], f"{at}.tool_calls") if msg.get("tool_calls") else ()
            )
            text = _content(msg.get("content"), f"{at}.content", nullable=bool(calls))
            call_names.update({c.id: c.name for c in calls})
            turns.append(Turn("assistant", text, calls))
        elif role == "tool":
            cid = msg.get("tool_call_id")
            if not isinstance(cid, str) or not cid:
                raise _bad(f"{at}.tool_call_id", "must be a non-empty string")
            text = _content(msg.get("content"), f"{at}.content", nullable=False)
            turns.append(Turn("tool", text, (), cid, call_names.get(cid)))
        else:
            raise _bad(f"{at}.role", "must be system, developer, user, assistant or tool")

    if not any(t.role == "user" for t in turns):
        raise _bad("messages", "at least one user message is required")
    last = messages[-1]
    if last["role"] == "assistant":
        raise _unsupported(
            f"messages[{len(messages) - 1}] as a trailing assistant message (prefill)"
        )

    tools = () if body.get("tool_choice") == "none" else _tools(body.get("tools") or [])
    options = body.get("stream_options")
    include_usage = isinstance(options, Mapping) and options.get("include_usage") is True
    return ChatRequest(
        model=model,
        system="\n\n".join(system),
        turns=tuple(turns),
        tools=tools,
        schema=_schema(body.get("response_format")),
        stream=body.get("stream") is True,
        include_usage=include_usage,
    )


def ignored_params(body: Mapping[str, Any]) -> tuple[str, ...]:
    if not isinstance(body, Mapping):  # parse_request refuses it; nothing is ignored
        return ()
    names = {k for k in IGNORABLE if body.get(k) is not None}
    choice = body.get("tool_choice")
    if choice == "required" or isinstance(choice, Mapping):
        names.add("tool_choice")
    return tuple(sorted(names))


def compact_json(value: Any) -> str:
    """JSON without spaces and without ASCII escaping: the one encoding used for tool arguments.

    Raises ValueError for NaN and infinity: they are not JSON.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def tool_calls_wire(calls: Sequence[ToolCall], *, indexed: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, c in enumerate(calls):
        arguments = compact_json(c.arguments)
        item: dict[str, Any] = {
            "id": c.id,
            "type": "function",
            "function": {"name": c.name, "arguments": arguments},
        }
        if indexed:
            item["index"] = i
        out.append(item)
    return out


def completion(
    *,
    id: str,
    created: int,
    model: str,
    text: str,
    tool_calls: Sequence[ToolCall],
    finish_reason: str,
    usage: Mapping[str, int],
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": (text or None) if tool_calls else text,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls_wire(tool_calls, indexed=False)
    return {
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason, "logprobs": None}
        ],
        "usage": dict(usage),
    }


def chunk(
    *,
    id: str,
    created: int,
    model: str,
    delta: Mapping[str, Any],
    finish_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": dict(delta), "finish_reason": finish_reason, "logprobs": None}
        ],
    }


def token_count(value: object) -> int:
    """A count from an event, or 0 for anything that is not one (a float with an integral value
    counts; a bool, a negative number, NaN or infinity does not)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def openai_usage(prompt: object, completion: object) -> dict[str, int]:
    """OpenAI's usage object from two counts as an event reported them (see `token_count`)."""
    p, c = token_count(prompt), token_count(completion)
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


def usage_chunk(*, id: str, created: int, model: str, usage: Mapping[str, int]) -> dict[str, Any]:
    return {
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [],
        "usage": dict(usage),
    }
