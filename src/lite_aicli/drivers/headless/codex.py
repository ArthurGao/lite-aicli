"""Codex (`codex exec --json`) as a plain model call on the user's ChatGPT plan (design §5.4, A5).

Verified against codex-cli 0.160.1 on 2026-12-01:
- `--ignore-user-config` drops `$CODEX_HOME/config.toml` (profiles, providers, MCP servers, hooks
  state); the sign-in in `$CODEX_HOME` still works. `--ignore-rules` drops execpolicy rules.
- Every tool feature that is on by default is switched off with `-c features.<name>=false`; with
  them off a model asked to run `ls /` answers that shell access is unavailable. Code mode, still
  listed as `exec`, fails closed once `code_mode_host` is off. A read-only sandbox in an empty
  directory and approval "never" stay as a second line.
- Events: `item.completed` with an `agent_message` (the reply is the last one; earlier ones are
  preambles), `turn.completed` with `usage` (`input_tokens` counts cached input; `output_tokens`
  counts reasoning), `turn.failed` / `error` with a message that is the API's JSON error.
- `codex login status` prints "Logged in using ChatGPT" for the plan's sign-in, "... API key" when
  a key is in use, which bills per token.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lite_aicli.drivers.base import DriverError
from lite_aicli.drivers.headless.driver import (
    CheckStatus,
    CliBase,
    DoctorCheck,
    Invocation,
    Outcome,
)
from lite_aicli.drivers.headless.process import Exit
from lite_aicli.drivers.wire import openai_usage

# Features on by default in 0.160.1 that give the model a tool or run user code (hooks, plugins).
DISABLED_FEATURES = (
    "shell_tool", "unified_exec", "apps", "browser_use", "browser_use_external", "computer_use",
    "hooks", "plugins", "image_generation", "multi_agent", "view_image", "goals",
    "code_mode_host", "collaboration_modes", "sleep_tool", "tool_suggest",
)  # fmt: skip
STATUS_TIMEOUT_S = 20.0
SIGNED_IN = "Logged in using ChatGPT"
_QUOTA_CODES = ("rate_limit_exceeded", "usage_limit_reached", "insufficient_quota")
# `codex login status` -> what the doctor says; the driver refuses all but "chatgpt".
LOGIN_CHECKS: dict[str, tuple[CheckStatus, str]] = {
    "chatgpt": ("ok", "signed in with ChatGPT"),
    "api_key": ("warn", "this login bills per token; the driver will refuse it"),
    "none": ("fail", "not signed in: run `codex login`"),
}


class CodexCli(CliBase):
    name = "codex"
    features = frozenset({"tools", "structured", "stream"})
    streams_text = False  # an agent message arrives whole
    # Never in the child's environment: keys and endpoints that would bill per token or send the
    # call elsewhere. CODEX_HOME stays: it is where the sign-in lives.
    scrubbed_prefixes = ("OPENAI_", "AZURE_OPENAI_", "CODEX_")
    kept_env = frozenset({"CODEX_HOME"})

    def invocation(
        self, binary: Sequence[str], model: str, run_dir: Path, work: Path, schema: Any | None
    ) -> Invocation:
        argv = [
            *binary, "exec", "--json", "--color", "never", "--ephemeral", "--skip-git-repo-check",
            "--ignore-user-config", "--ignore-rules", "-s", "read-only", "-C", str(work),
            "-m", model, "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
        ]  # fmt: skip
        for feature in DISABLED_FEATURES:
            argv += ["-c", f"features.{feature}=false"]
        files: dict[str, str] = {}
        if schema is not None:
            files["schema.json"] = json.dumps(schema)
            argv += ["--output-schema", str(run_dir / "schema.json")]
        argv.append("-")  # the prompt on stdin
        return Invocation(argv, self.child_env(), files)

    async def check_billing(self, binary: Sequence[str], env: Mapping[str, str], cwd: Path) -> None:
        try:
            state = await asyncio.to_thread(login_state, binary, env, cwd)
        except (OSError, subprocess.SubprocessError) as exc:
            raise DriverError(
                502,
                "liteaicli_upstream_error",
                f"`codex login status` failed ({type(exc).__name__})",
            ) from None
        if state == "chatgpt":
            return
        if state == "api_key":
            raise DriverError(
                502,
                "liteaicli_api_billing",
                "Codex is signed in with an API key, which bills per token, not the ChatGPT plan; "
                "aborted. Run `codex logout`, then `codex login` with ChatGPT.",
            )
        raise not_signed_in()

    def reader(self) -> CodexReader:
        return CodexReader()

    def doctor_checks(self, binary: str, environ: Mapping[str, str]) -> list[DoctorCheck]:
        try:
            state = login_state([binary], self.scrubbed(environ))
        except (OSError, subprocess.SubprocessError) as exc:
            return [("codex login", "fail", f"`codex login status` failed ({type(exc).__name__})")]
        return [("codex login", *LOGIN_CHECKS[state])]


def login_state(binary: Sequence[str], env: Mapping[str, str], cwd: Path | None = None) -> str:
    """ "chatgpt", "api_key" or "none", from `codex login status` run with `env` in an empty
    directory (no project configuration is read); raises OSError / SubprocessError."""
    with tempfile.TemporaryDirectory(prefix="liteaicli-codex-status-") as fresh:
        done = subprocess.run(
            [*binary, "login", "status"],
            env=dict(env),
            cwd=cwd if cwd is not None else fresh,
            capture_output=True,
            text=True,
            timeout=STATUS_TIMEOUT_S,
            check=False,
        )
    said = f"{done.stdout}\n{done.stderr}"
    if SIGNED_IN in said:
        return "chatgpt"
    return "api_key" if "API key" in said else "none"


def not_signed_in() -> DriverError:
    return DriverError(
        502, "liteaicli_not_signed_in", "Codex is not signed in: run `codex login` (ChatGPT)"
    )


class CodexReader:
    def __init__(self) -> None:
        self._messages: list[str] = []
        self._usage: dict[str, int] | None = None
        self._error: str | None = None

    def read(self, event: Mapping[str, Any]) -> str | None:
        kind = event.get("type")
        if kind == "item.completed":
            item = event.get("item")
            if isinstance(item, Mapping) and item.get("type") == "agent_message":
                text = item.get("text")
                if isinstance(text, str):
                    self._messages.append(text)
        elif kind == "turn.completed":
            usage = event.get("usage")
            if isinstance(usage, Mapping):
                self._usage = openai_usage(usage.get("input_tokens"), usage.get("output_tokens"))
        elif kind == "turn.failed":
            error = event.get("error")
            message = error.get("message") if isinstance(error, Mapping) else None
            self._error = message if isinstance(message, str) else ""
        elif kind == "error" and self._error is None:
            message = event.get("message")
            self._error = message if isinstance(message, str) else ""
        return None

    def finish(self, exit: Exit) -> Outcome:
        if self._error is not None:
            raise _api_error(self._error)
        if self._usage is None or not self._messages:
            raise DriverError(
                502,
                "liteaicli_upstream_error",
                f"codex ended without a reply (exit code {exit.returncode})",
            )
        return Outcome(self._messages[-1], self._usage)


def _api_error(message: str) -> DriverError:
    """The API's own error kind; never its text, which could quote the request."""
    status, code = None, None
    try:
        body = json.loads(message)
    except (ValueError, RecursionError):
        body = None
    if isinstance(body, Mapping):
        status = body.get("status")
        inner = body.get("error")
        if isinstance(inner, Mapping):
            code = inner.get("code") or inner.get("type")
    if status == 429 or code in _QUOTA_CODES:
        return DriverError(429, "liteaicli_upstream_quota", "the ChatGPT plan refused the call")
    if status == 401:
        return not_signed_in()
    what = code if isinstance(code, str) and code.replace("_", "").isalnum() else "error"
    shown = f"HTTP {status}, {what}" if type(status) is int else what
    return DriverError(502, "liteaicli_upstream_error", f"codex call failed: {shown}")
