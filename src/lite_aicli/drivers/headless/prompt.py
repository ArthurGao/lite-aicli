"""A chat-completions request -> the one text prompt a headless CLI reads on stdin.

A headless CLI has no way to offer the host's tools as real tools, so they are described in the
prompt and a call is written in the transcript's own `<tool_call>` markup, which the driver reads
back (`read_back_written_calls`). The system prompt and every turn are escaped, so no part can
close its block and forge another.
"""

from lite_aicli.drivers.transcript import REPLY_INSTRUCTION, escape, transcript
from lite_aicli.drivers.wire import ChatRequest, compact_json

TOOL_INSTRUCTION = (
    "Answer the final user turn, or call one or more of the tools above if one is still needed. "
    "Output only the reply or only the calls."
)
CALL_FORMAT = (
    "To call a tool, write exactly "
    '<tool_call name="TOOL_NAME">{JSON arguments}</tool_call> '
    "for each call and nothing after the calls. Never call any other tool."
)
SCHEMA_INSTRUCTION = (
    "Reply with only one JSON value that matches this JSON Schema, with no prose and no code "
    "fence: "
)


def headless_prompt(request: ChatRequest) -> str:
    parts: list[str] = []
    if request.system:
        parts.append(f"<system>\n{escape(request.system)}\n</system>\n\n")
    if request.tools:
        parts.append("<tools>\n")
        for tool in request.tools:
            parts.append(  # a name is [A-Za-z0-9_-] (drivers.wire): nothing to escape
                f'<tool name="{tool.name}">'
                f"<description>{escape(tool.description)}</description>"
                f"<parameters>{escape(compact_json(tool.parameters))}</parameters></tool>\n"
            )
        parts.append(f"</tools>\n{CALL_FORMAT}\n\n")
    if request.schema is not None:
        parts.append(f"{SCHEMA_INSTRUCTION}{compact_json(request.schema)}\n\n")
    parts.append(transcript(request.turns))
    parts.append(f"\n{TOOL_INSTRUCTION if request.tools else REPLY_INSTRUCTION}")
    return "".join(parts)
