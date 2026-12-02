"""A parsed chat-completions request -> (system prompt, prompt) for the Agent SDK.

The SDK takes one prompt per call, so a multi-turn history is serialised as the tagged transcript
of `drivers.transcript`, which also reads back calls a model wrote in it instead of calling a
tool (re-exported here, where the Claude driver and its tests have always found them).
"""

from dataclasses import dataclass

from lite_aicli.drivers.transcript import ASCII_WHITESPACE as ASCII_WHITESPACE
from lite_aicli.drivers.transcript import REPLY_INSTRUCTION as REPLY_INSTRUCTION
from lite_aicli.drivers.transcript import WrittenCall as WrittenCall
from lite_aicli.drivers.transcript import _tool_call as _tool_call
from lite_aicli.drivers.transcript import only_closing_tags as only_closing_tags
from lite_aicli.drivers.transcript import read_back_written_calls as read_back_written_calls
from lite_aicli.drivers.transcript import transcript
from lite_aicli.drivers.transcript import written_calls as written_calls
from lite_aicli.drivers.wire import ChatRequest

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
    tail = TOOL_INSTRUCTION if with_tools else REPLY_INSTRUCTION
    return SdkPrompt(request.system, f"{transcript(turns)}\n{tail}")
