"""One run of the `claude` CLI through the Agent SDK, as a plain model call (design §5.4).

Ported from llm-gateway's measured runner; verified against claude-agent-sdk 0.2.174 (bundled
CLI 2.1.310):
- query(*, prompt, options, transport) is an async generator; closing it (aclose) stops the CLI
  child. It is always closed here, under a shielded cancel scope, on every way out.
- The child env is os.environ + options.env, built inside SubprocessCLITransport.connect();
  options.env cannot delete a variable. ScrubbedEnvTransport therefore prefixes the command with
  `env -u ...`, so every Anthropic / Claude Code variable but the sign-in is absent from the CLI
  process without touching this process's environment (POSIX only).
- Isolation: tools=[] (no built-in tool), permission_mode="dontAsk", a fixed max_turns,
  setting_sources=[] (no user / project / local settings, so no CLAUDE.md, hooks or configured
  MCP servers), skills=[], plugins=[], only our own MCP server + strict_mcp_config,
  verbatim_prompts (no @file or slash commands), and a fresh empty cwd per call.
- SystemMessage(init).data["apiKeySource"] says how the CLI authenticated; only "none" (no API
  key in use: the subscription sign-in) lets the run go on, and nothing (a text delta, an
  assistant message, a result) is passed on or accepted before that init message was read.
- Host tools are offered as in-process SDK MCP tools (server "client", seen by the model as
  `mcp__client__<name>`); a PreToolUse hook answers "defer" for every call (but the CLI's own
  StructuredOutput call when a schema was asked), so the run stops with stop_reason
  "tool_deferred" and nothing is executed (their handler raises). All tool_use
  blocks of the turn arrive in the AssistantMessage, so calls are read from there.
- With include_partial_messages the CLI also emits StreamEvent messages carrying the raw API
  stream events; text deltas are passed on as TextDelta.
"""

import contextvars
import os
import re
import shutil
import tempfile
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Collection,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, cast

import anyio
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    Message,
    RateLimitEvent,
    ResultError,
    ResultMessage,
    SdkMcpTool,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
    Transport,
    create_sdk_mcp_server,
    tool,
)
from claude_agent_sdk import query as sdk_query

# verified: claude-agent-sdk 0.2.174 (private module; SubprocessCLITransport(prompt, options))
from claude_agent_sdk._internal.transport import subprocess_cli
from claude_agent_sdk._internal.transport.subprocess_cli import SubprocessCLITransport
from claude_agent_sdk.types import HookCallback, HookContext, HookInput, SyncHookJSONOutput

from lite_aicli.drivers.base import DriverError
from lite_aicli.drivers.claude.prompt import SdkPrompt
from lite_aicli.drivers.wire import ToolCall, ToolSpec

# Never in the CLI's environment (design §5.4): the CLI reads billing, endpoint, provider,
# plugin, settings and OAuth configuration from many variables, and keeps adding names, so the
# rule is inverted: these three are always unset, and so is every variable present that is named
# CLAUDECODE or starts with one of the prefixes, except the names in KEPT_ENV.
SCRUBBED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
SCRUBBED_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDE_")
SCRUBBED_NAMES = ("CLAUDECODE",)
# The sign-in (CLAUDE_CODE_OAUTH_TOKEN, CLAUDE_CONFIG_DIR) and the names the SDK itself sets for
# the child in connect() (verified: claude-agent-sdk 0.2.174, subprocess_cli.py): `env -u` acts on
# the merged environment, so unsetting one of these would strip the SDK's own value whenever the
# parent also has the name. CLAUDE_CODE_ENABLE_SDK_FILE_CHECKPOINTING is set by the SDK only when
# enable_file_checkpointing is on, which the runner never asks for, so it is not kept.
KEPT_ENV = frozenset(
    {
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_ENTRYPOINT",
        "CLAUDE_AGENT_SDK_VERSION",
        "CLAUDE_CODE_SDK_READS_SESSION_STATE",
    }
)
# apiKeySource values (SystemMessage init) under which a run may go on: an allowlist, so a value
# the CLI adds later is refused. "none" means no API key is in use (a claude.ai sign-in); the
# bundled CLI 2.1.310 also reports ANTHROPIC_API_KEY, apiKeyHelper and "/login managed key" (a
# Console API key stored by /login), each billed to the API.
SUBSCRIPTION_KEY_SOURCES = frozenset({"none"})
# The sources an error message may name; any other value is the CLI's text and is not echoed.
_KNOWN_API_KEY_SOURCES = frozenset({"ANTHROPIC_API_KEY", "apiKeyHelper", "/login managed key"})
_NOT_CONFIRMED = "Claude CLI did not report its sign-in; could not confirm the subscription sign-in"
CLIENT_SERVER = "client"  # the in-process MCP server carrying the host's tools
TOOL_PREFIX = f"mcp__{CLIENT_SERVER}__"  # how the model sees a host tool's name
STRUCTURED_OUTPUT_TOOL = "StructuredOutput"  # the CLI's own tool for output_format
STRUCTURED_RETRIES = 2  # extra turns for a structured answer off its schema
_LABEL = re.compile(r"^[a-z][a-z0-9_]{0,63}$")  # a CLI subtype / reason, never free text
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")  # an exception type's name
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")  # what a tool name looks like


def host_tool_name(raw: str, offered: Collection[str]) -> str | None:
    """The host's name for a tool the model called (prefixed or bare), or None if not offered."""
    name = raw.removeprefix(TOOL_PREFIX)
    return name if name in offered else None


QueryFn = Callable[..., AsyncIterator[Message]]
TransportFactory = Callable[[str, ClaudeAgentOptions], Transport]


@dataclass(frozen=True)
class RunnerOptions:
    max_concurrency: int = 2
    timeout_s: float = 300.0


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class RunResult:
    text: str
    structured: Any
    usage: dict[str, Any]
    stop_reason: str | None
    tool_calls: tuple[ToolCall, ...] = ()


class ScrubbedEnvTransport(SubprocessCLITransport):
    """Subprocess transport whose CLI process never sees Anthropic API credentials, a provider
    switch or another Anthropic endpoint."""

    def __init__(self, prompt: str, options: ClaudeAgentOptions) -> None:
        # Checked here too, where the runner builds the transport: inside connect() a
        # RuntimeError would be mapped to an SDK failure, and a programming error must stay one.
        _refuse_scrubbed_options_env(options)
        super().__init__(prompt, options)

    async def connect(self) -> None:
        if ENV_PREFIX:
            await super().connect()
            return
        # Windows: no /usr/bin/env, so the spawn call itself drops the names (see _ScrubbingAnyio).
        token = _SCRUB_SPAWN.set(True)
        try:
            await super().connect()
        finally:
            _SCRUB_SPAWN.reset(token)

    def _build_command(self) -> list[str]:  # verified: claude-agent-sdk 0.2.174
        # verified: claude-agent-sdk 0.2.174 - connect() builds the command first, then spawns it
        # with os.environ + options.env; `env -u` acts on that merged environment, but its list is
        # read from os.environ here, so a scrubbed name arriving only through options.env would
        # pass. The runner never sets options.env: anything that does is a programming error.
        _refuse_scrubbed_options_env(self._options)
        if not ENV_PREFIX:  # Windows: the spawn itself drops the names (connect)
            return super()._build_command()
        present = sorted(
            n for n in os.environ if _scrubbed(n) and n not in SCRUBBED_ENV and "=" not in n
        )
        unset = [arg for name in (*SCRUBBED_ENV, *present) for arg in ("-u", name)]
        return ["/usr/bin/env", *unset, *super()._build_command()]

    async def _check_claude_version(self) -> None:  # verified: claude-agent-sdk 0.2.174
        # The SDK probes `claude -v` before every spawn, without the env scrub above and inside
        # our concurrency slot. It runs its own bundled, version-matched CLI, so skip the probe.
        return None


# POSIX starts the CLI through `/usr/bin/env -u …`; Windows has no such program, so there the
# environment the SDK passes to its spawn call is filtered instead (design §5.4, §15 Windows).
ENV_PREFIX = os.name != "nt"
_SCRUB_SPAWN: contextvars.ContextVar[bool] = contextvars.ContextVar("liteaicli_scrub_spawn")


class _ScrubbingAnyio:
    """Stands in for `anyio` inside the SDK's transport module (verified: claude-agent-sdk 0.2.174
    spawns with `anyio.open_process(cmd, ..., env=process_env)` in connect()). Inside a
    ScrubbedEnvTransport.connect() on Windows it drops the scrubbed names from `env`; every other
    use, and every other attribute, is anyio's own."""

    def __getattr__(self, name: str) -> Any:
        return getattr(anyio, name)

    async def open_process(self, *args: Any, **kwargs: Any) -> Any:
        if _SCRUB_SPAWN.get(False) and kwargs.get("env") is not None:
            kwargs["env"] = scrubbed_env(kwargs["env"])
        return await anyio.open_process(*args, **kwargs)


# Once, also when this module is reloaded in tests (the SDK module keeps the first proxy).
if not isinstance(getattr(subprocess_cli, "anyio", None), _ScrubbingAnyio):
    setattr(subprocess_cli, "anyio", _ScrubbingAnyio())  # noqa: B010 - a private, untyped slot


def scrubbed_env(environ: Mapping[str, str]) -> dict[str, str]:
    """`environ` without the names the driver's child never sees (the same predicate)."""
    return {k: v for k, v in environ.items() if not _scrubbed(k)}


def _refuse_scrubbed_options_env(options: ClaudeAgentOptions) -> None:
    carried = sorted(n for n in options.env if _scrubbed(n))
    if carried:
        raise RuntimeError(f"options.env may not carry {', '.join(carried)}")


def _scrubbed(name: str) -> bool:
    if name in KEPT_ENV:
        return False
    return name in SCRUBBED_ENV or name in SCRUBBED_NAMES or name.startswith(SCRUBBED_PREFIXES)


class ClaudeRunner:
    """Runs the Agent SDK as a plain model call, at most `max_concurrency` at a time."""

    def __init__(
        self,
        options: RunnerOptions = RunnerOptions(),  # noqa: B008 - frozen, so safe to share
        *,
        query: QueryFn = sdk_query,
        transport_factory: TransportFactory = ScrubbedEnvTransport,
    ) -> None:
        self._options = options
        self._query = query
        self._transport_factory = transport_factory
        self._slots = anyio.Semaphore(options.max_concurrency)

    async def run(
        self,
        prompt: SdkPrompt,
        model: str,
        *,
        schema: dict[str, Any] | None = None,
        tools: Sequence[ToolSpec] = (),
    ) -> RunResult:
        final: RunResult | None = None
        async for item in self.events(prompt, model, schema=schema, tools=tools):
            if isinstance(item, RunResult):
                final = item
        assert final is not None  # events() ends with a RunResult or raises
        return final

    async def events(
        self,
        prompt: SdkPrompt,
        model: str,
        *,
        schema: dict[str, Any] | None = None,
        tools: Sequence[ToolSpec] = (),
        partial: bool = False,
        on_usage: Callable[[dict[str, int]], None] | None = None,
    ) -> AsyncGenerator[TextDelta | RunResult, None]:
        """Zero or more TextDelta (only when partial), then exactly one RunResult, or raises
        DriverError. Closing it early or cancelling its consumer stops the CLI and cleans up.

        With `partial`, `on_usage` is called with the run's Messages-API usage so far (summed
        over its messages) each time a partial `message_start` or `message_delta` event changes it.
        """
        async with self._slots:  # held for the generator's whole life
            cwd = await anyio.to_thread.run_sync(tempfile.mkdtemp, "", "liteaicli-claude-")
            try:
                options = _sdk_options(prompt, model, schema, tools, partial, cwd)
                transport = self._transport_factory(prompt.prompt, options)
                # query() is declared as AsyncIterator but is an async generator; aclose() stops
                # the CLI.
                stream = cast(
                    AsyncGenerator[Message, None],
                    self._query(prompt=prompt.prompt, options=options, transport=transport),
                )
                try:
                    reader = _Reader({t.name for t in tools}, schema is not None)
                    # One deadline for the whole run; no cancel scope spans a yield, because a
                    # yield hands control to the consumer's own scopes.
                    deadline = anyio.current_time() + self._options.timeout_s
                    while True:
                        message = await self._next(stream, deadline)
                        if message is None:
                            break
                        delta = reader.read(message)
                        if reader.usage_changed and on_usage is not None:
                            on_usage(reader.usage_so_far())
                        if delta is not None and partial:
                            yield delta
                    yield reader.finish()
                finally:
                    with anyio.CancelScope(shield=True):
                        await stream.aclose()
            finally:
                with anyio.CancelScope(shield=True):  # clean up even when the caller is cancelled
                    await anyio.to_thread.run_sync(shutil.rmtree, cwd, True)

    async def _next(self, stream: AsyncGenerator[Message, None], deadline: float) -> Message | None:
        # move_on_after, not fail_after: only this scope's own cancellation is the driver's
        # deadline; a TimeoutError raised inside the SDK is an SDK failure like any other.
        with anyio.move_on_after(max(0.0, deadline - anyio.current_time())) as scope:
            try:
                message = await anext(stream, None)
            except DriverError:
                raise
            except Exception as exc:  # never BaseException: cancellation must pass through
                if not scope.cancel_called:
                    # from None: the SDK's own text can quote the prompt or the CLI's output.
                    raise _sdk_failure(exc) from None
            else:
                if not scope.cancel_called:
                    return message
        raise DriverError(
            504,
            "liteaicli_timeout",
            f"claude-agent-sdk call exceeded timeout_s={self._options.timeout_s}",
        )


def _sdk_options(
    prompt: SdkPrompt,
    model: str,
    schema: dict[str, Any] | None,
    tools: Sequence[ToolSpec],
    partial: bool,
    cwd: str,
) -> ClaudeAgentOptions:
    return ClaudeAgentOptions(
        tools=[],  # never a built-in tool
        allowed_tools=[f"{TOOL_PREFIX}{t.name}" for t in tools],
        permission_mode="dontAsk",
        # A tool call stops the run (deferred); the second turn only lets the call be made.
        # Structured output goes through the CLI's StructuredOutput tool: an answer off the
        # schema is retried in another turn (llm-gateway measured max_turns=1 failing ~1 in 5
        # with error_max_turns, 2026-11-22), so it gets two more.
        max_turns=(2 if tools else 1) + (STRUCTURED_RETRIES if schema is not None else 0),
        system_prompt=prompt.system_prompt,
        setting_sources=[],
        skills=[],
        plugins=[],
        mcp_servers=(
            {
                CLIENT_SERVER: create_sdk_mcp_server(
                    CLIENT_SERVER, tools=[_offered(t) for t in tools]
                )
            }
            if tools
            else {}
        ),
        hooks=(
            {"PreToolUse": [HookMatcher(matcher=None, hooks=[_defer_hook(schema is not None)])]}
            if tools
            else None
        ),
        strict_mcp_config=True,
        verbatim_prompts=True,
        cwd=cwd,
        model=model,
        output_format={"type": "json_schema", "schema": schema} if schema is not None else None,
        include_partial_messages=partial,
        # Claude Code saves every run as a session transcript under ~/.claude/projects/<cwd>/,
        # the whole prompt and reply; rule 15 keeps no such text. Measured 2026-11-30 on SDK 0.2.174
        # / CLI 2.1.310: honoured in the SDK's stream-json mode (0 transcripts with it, 1 without).
        extra_args={"no-session-persistence": None},
    )


class _Reader:
    """Reads the SDK's messages of one run into text deltas and the final RunResult."""

    def __init__(self, offered: set[str], structured: bool) -> None:
        self._offered = offered
        self._structured = structured
        self._texts: list[str] = []
        self._calls: list[ToolCall] = []
        self._final: ResultMessage | None = None
        self._signed_in = False  # set once the init message reported the subscription
        self._usage_done = dict.fromkeys(_USAGE_KEYS, 0)  # messages already ended
        self._usage_now = dict.fromkeys(_USAGE_KEYS, 0)  # the message being streamed
        self.usage_changed = False  # whether the last `read` changed `usage_so_far`

    def read(self, message: Message) -> TextDelta | None:
        if isinstance(message, SystemMessage) and message.subtype == "init":
            _check_key_source(message.data.get("apiKeySource"))
            self._signed_in = True
            return None
        if isinstance(message, (StreamEvent, AssistantMessage, ResultMessage)) and not (
            self._signed_in
        ):
            # The billing lock is passed before anything is yielded or accepted.
            raise _billing(_NOT_CONFIRMED)
        self.usage_changed = False
        if isinstance(message, StreamEvent):
            self.usage_changed = self._track_usage(message.event)
            return _text_delta(message.event)
        elif isinstance(message, AssistantMessage):
            if message.error is not None:
                raise _assistant_error(message.error)
            self._texts += [b.text for b in message.content if isinstance(b, TextBlock)]
            self._calls += [
                _client_call(b, self._offered)
                for b in message.content
                if isinstance(b, ToolUseBlock) and not self._answers_schema(b)
            ]
        elif isinstance(message, RateLimitEvent):
            if message.rate_limit_info.status == "rejected":
                raise DriverError(
                    429, "liteaicli_upstream_quota", "Claude subscription rate limit reached"
                )
        elif isinstance(message, ResultMessage):
            self._final = message
        return None

    def usage_so_far(self) -> dict[str, int]:
        return {k: self._usage_done[k] + self._usage_now[k] for k in _USAGE_KEYS}

    def _track_usage(self, event: dict[str, Any]) -> bool:
        """Reads a raw Messages-API stream event's usage (verified in the bundled CLI 2.1.310's
        stream accumulator): `message_start.message.usage` opens a message with its prompt side,
        `message_delta.usage` replaces the counts it carries (`output_tokens` is cumulative)."""
        kind = event.get("type")
        if kind == "message_start":
            message = event.get("message")
            usage = message.get("usage") if isinstance(message, dict) else None
            for k in _USAGE_KEYS:
                self._usage_done[k] += self._usage_now[k]
            self._usage_now = dict.fromkeys(_USAGE_KEYS, 0)
        elif kind == "message_delta":
            usage = event.get("usage")
        else:
            return False
        if isinstance(usage, dict):
            for k in _USAGE_KEYS:
                if usage.get(k) is not None:
                    self._usage_now[k] = token_count(usage[k])
        return True

    def finish(self) -> RunResult:
        final = self._final
        if final is None:
            raise _upstream("claude-agent-sdk call ended without a result")
        if final.is_error:
            raise _result_error(final)
        return RunResult(
            text="".join(self._texts) or (final.result or ""),
            structured=final.structured_output,
            usage=dict(final.usage or {}),
            stop_reason=final.stop_reason,
            tool_calls=tuple(self._calls),
        )

    def _answers_schema(self, block: ToolUseBlock) -> bool:
        # With output_format set, the CLI answers through its own StructuredOutput tool and the
        # result arrives in ResultMessage.structured_output (claude-agent-sdk 0.2.174).
        return self._structured and block.name == STRUCTURED_OUTPUT_TOOL


_USAGE_KEYS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


def token_count(value: object) -> int:
    """A count from an event, or 0 for anything that is not one (a float with an integral value
    counts; a bool, a negative number, NaN or infinity does not)."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def _text_delta(event: dict[str, Any]) -> TextDelta | None:
    delta = event.get("delta")
    if event.get("type") != "content_block_delta" or not isinstance(delta, dict):
        return None
    text = delta.get("text")
    if delta.get("type") != "text_delta" or not isinstance(text, str):
        return None
    return TextDelta(text)


async def _never_run(_args: dict[str, Any]) -> dict[str, Any]:
    raise RuntimeError("host tools are deferred to the host, never run by lite-aicli")


def _offered(spec: ToolSpec) -> SdkMcpTool[Any]:
    # verified: claude-agent-sdk 0.2.174 - the SDK keeps a dict as a JSON schema only when it has
    # both `type` and `properties` (_build_input_schema); otherwise it reads it as a
    # {param: type} map, so {"type": "object"} would gain a required string property "type".
    # The defaults go first: every key of the caller's schema wins.
    schema = {"type": "object", "properties": {}, **spec.parameters}
    return tool(spec.name, spec.description, schema)(_never_run)


def _defer_hook(structured: bool) -> HookCallback:
    """The PreToolUse hook: defers every tool call, so nothing runs and the run stops with it.

    With a schema asked, the CLI answers through its own StructuredOutput tool: deferring that
    would end the run without the structured value, so it gets no decision (an empty output, as
    if there were no hook) and the CLI handles it as usual.
    """

    async def hook(
        data: HookInput, _tool_use_id: str | None, _context: HookContext
    ) -> SyncHookJSONOutput:
        # verified: claude-agent-sdk 0.2.174 - PreToolUseHookInput.tool_name
        if structured and data.get("tool_name") == STRUCTURED_OUTPUT_TOOL:
            return {}
        return {
            "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "defer"}
        }

    return hook


def _client_call(block: ToolUseBlock, offered: set[str]) -> ToolCall:
    # The transcript names earlier calls by their host names, so the model may call a tool
    # unprefixed (llm-gateway, seen 2026-10-31); a bare name counts when it is one of this
    # request's tools, anything else is refused.
    name = host_tool_name(block.name, offered)
    if name is None:
        # the name is the model's own text and this message may be logged: quote only a plain name
        shown = repr(block.name) if _TOOL_NAME.match(block.name) else "an unknown tool"
        raise _upstream(f"the model called {shown}, which is not one of the host's tools")
    return ToolCall(block.id, name, dict(block.input))


def _check_key_source(source: object) -> None:
    if source is None:
        raise _billing(_NOT_CONFIRMED)
    if not isinstance(source, str):  # a list or object is not a source (and is unhashable)
        source = ""
    if source in SUBSCRIPTION_KEY_SOURCES:
        return
    if source in _KNOWN_API_KEY_SOURCES:
        raise _billing(
            f"Claude CLI would authenticate with {source} and bill the API, not the subscription; "
            "aborted. Remove that credential from the CLI's environment or settings."
        )
    raise _billing(
        "Claude CLI would authenticate with an unrecognised credential source, not the "
        "subscription; aborted."
    )


def _billing(message: str) -> DriverError:
    return DriverError(502, "liteaicli_api_billing", message)


def _assistant_error(kind: str) -> DriverError:
    if kind in ("rate_limit", "billing_error"):
        return _quota(kind)
    if kind == "authentication_failed":
        return DriverError(
            502,
            "liteaicli_not_signed_in",
            "Claude sign-in missing or expired: run `claude` and `/login`",
        )
    return _upstream(f"claude-agent-sdk call failed: {_describe(kind, None, None)}")


def _result_error(result: ResultMessage) -> DriverError:
    if result.api_error_status == 429:
        return _quota("HTTP 429")
    detail = _describe(result.subtype, None, result.api_error_status)
    return _upstream(f"claude-agent-sdk call failed: {detail}")


def _quota(detail: str) -> DriverError:
    return DriverError(
        429, "liteaicli_upstream_quota", f"Claude subscription refused the call: {detail}"
    )


def _upstream(message: str) -> DriverError:
    return DriverError(502, "liteaicli_upstream_error", message)


def _sdk_failure(exc: Exception) -> DriverError:
    if isinstance(exc, ResultError) and exc.api_error_status == 429:
        return _quota("HTTP 429")
    return _upstream(f"claude-agent-sdk failed: {_why(exc)}")


def _why(exc: Exception) -> str:
    """The exception's type, and for a failed CLI result (`ResultError`, claude-agent-sdk 0.2.174)
    its subtype, terminal reason and API status — never its text, result or errors, which can
    quote the prompt or the CLI's output (the SDK also raises bare `Exception`s carrying CLI
    text, e.g. in _internal/query.py)."""
    if isinstance(exc, ResultError):
        return f"ResultError ({_describe(exc.subtype, exc.terminal_reason, exc.api_error_status)})"
    name = type(exc).__name__
    return name if _IDENTIFIER.fullmatch(name) else "Exception"


def _describe(subtype: str | None, reason: str | None, status: int | None) -> str:
    """`subtype, reason (HTTP n)`; a value that is not a plain label is shown as `other`, so a
    field the SDK one day fills with prose never reaches a log."""
    labels = [v if _LABEL.match(v) else "other" for v in (subtype, reason) if v]
    http = f" (HTTP {status})" if status is not None else ""
    return f"{', '.join(labels) or 'unknown'}{http}"
