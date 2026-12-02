"""Gemini CLI (`gemini -p -o stream-json`) as a plain model call on the user's Google sign-in
(design §5.4, A5). Google's terms forbid driving Gemini CLI's sign-in from other software and
accounts have been suspended for it (§3): the owner chose to offer it with that warning.

Read from the installed @google/gemini-cli 0.71.1 (its bundle and docs) on 2026-12-01; tested
against a fake CLI only, by the owner's choice:
- A system settings file named by GEMINI_CLI_SYSTEM_SETTINGS_PATH overrides every other settings
  layer. The driver writes one per run: no built-in tools (`tools.core` names none), no tool
  discovery, no MCP server, hooks, skills, extensions or sub-agents, and
  `security.auth.enforcedType` "oauth-personal": the Google sign-in, never an API key or Vertex.
- `-o stream-json` prints `init`, `message` (`role`, `content`, `delta`), `tool_use`,
  `tool_result`, `error` (`severity`, `message`) and one `result` (`status` "success" with
  `stats` {input_tokens, output_tokens, total_tokens, ...}, or "error" with `error` {type,
  message}). Exit code 0, 1 (API failure) or 42 (bad input).
- `-p` text is appended to stdin; the whole prompt goes on stdin.
"""

from __future__ import annotations

import json
import os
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

SETTINGS_FILE = "system-settings.json"
# Gemini CLI fills in from a `.env` only names that are not set (0.71.1, loadEnvironment) and
# still reads ~/.env with --ignore-env. These pick a key, an endpoint, a project or Vertex: they are
# set empty, so no `.env` can supply them.
BLANKED_ENV = (
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL",
    "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_GCA", "GOOGLE_APPLICATION_CREDENTIALS", "GEMINI_MODEL",
    "GEMINI_CLI_SYSTEM_DEFAULTS_PATH",
)  # fmt: skip
NO_TOOL = "liteaicli_no_tool"  # an allowlist entry that names no real tool
# Overrides every user and workspace setting for the run (see the module docstring).
SYSTEM_SETTINGS: dict[str, Any] = {
    "tools": {"core": [NO_TOOL], "exclude": [], "discoveryCommand": "", "callCommand": ""},
    "mcp": {"allowed": [NO_TOOL]},
    "mcpServers": {},
    "hooksConfig": {"enabled": False},
    "skills": {"enabled": False},
    "experimental": {"enableAgents": False},
    "admin": {"extensions": {"enabled": False}, "mcp": {"enabled": False},
              "skills": {"enabled": False}},
    "general": {"checkpointing": {"enabled": False}},
    "context": {"fileName": "LITEAICLI_NO_CONTEXT.md"},
    "advanced": {"ignoreLocalEnv": True},  # no `.env` search (see BLANKED_ENV for ~/.env)
    "security": {"auth": {"enforcedType": "oauth-personal"}},
}  # fmt: skip
_SETTINGS_TEXT = json.dumps(SYSTEM_SETTINGS)
GOOGLE_SIGN_IN = "oauth-personal"
TERMS = "Google's terms forbid this use of the sign-in; accounts have been suspended for it"
_QUOTA_WORDS = ("RESOURCE_EXHAUSTED", "429", "quota", "rate limit")
_AUTH_WORDS = ("auth", "login", "credential", "UNAUTHENTICATED", "401")
_LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")


class GeminiCli(CliBase):
    name = "gemini"
    features = frozenset({"tools", "structured", "stream"})
    streams_text = True
    # Never in the child's environment: API keys, Vertex / Cloud switches, endpoints, settings
    # paths. GEMINI_CLI_HOME stays: it is where the sign-in lives.
    scrubbed_prefixes = ("GEMINI_", "GOOGLE_", "CLOUDSDK_")
    kept_env = frozenset({"GEMINI_CLI_HOME"})

    def invocation(
        self, binary: Sequence[str], model: str, run_dir: Path, work: Path, schema: Any | None
    ) -> Invocation:
        argv = [
            *binary, "-p", " ", "-o", "stream-json", "-m", model,
            "--approval-mode", "default", "-e", "none", "--skip-trust", "--ignore-env",
        ]  # fmt: skip
        env = self.child_env() | dict.fromkeys(BLANKED_ENV, "")
        env["GEMINI_CLI_SYSTEM_SETTINGS_PATH"] = str(run_dir / SETTINGS_FILE)
        return Invocation(argv, env, {SETTINGS_FILE: _SETTINGS_TEXT})

    async def check_billing(self, binary: Sequence[str], env: Mapping[str, str], cwd: Path) -> None:
        """The run's own settings enforce the Google sign-in (`enforcedType`) and its environment
        carries no key, so a run cannot bill an API key; nothing to ask the CLI first."""

    def reader(self) -> GeminiReader:
        return GeminiReader()

    def doctor_checks(self, binary: str, environ: Mapping[str, str]) -> list[DoctorCheck]:
        """Which sign-in the user's settings name (never a credential file), and the terms."""
        home = environ.get("GEMINI_CLI_HOME") or os.path.expanduser("~")
        try:
            with open(Path(home) / ".gemini" / "settings.json", encoding="utf-8") as fh:
                settings = json.loads(fh.read(1_000_000))
        except (OSError, ValueError, RecursionError):
            settings = None
        auth = settings.get("security", {}).get("auth", {}) if isinstance(settings, dict) else {}
        chosen = auth.get("selectedType") if isinstance(auth, dict) else None
        login: tuple[CheckStatus, str]
        if chosen == GOOGLE_SIGN_IN:
            login = ("ok", "signed in with Google")
        elif isinstance(chosen, str) and chosen:
            shown = chosen if set(chosen) <= _LABEL_CHARS and len(chosen) <= 40 else "?"
            login = ("warn", f"signed in with {shown}; the driver allows only the Google sign-in")
        else:
            login = ("fail", "not signed in: run `gemini` and choose Sign in with Google")
        return [("gemini login", *login), ("Google terms", "warn", TERMS)]


class GeminiReader:
    def __init__(self) -> None:
        self._parts: list[str] = []
        self._usage: dict[str, int] | None = None
        self._error: str | None = None
        self._tool_used = False

    def read(self, event: Mapping[str, Any]) -> str | None:
        kind = event.get("type")
        if kind == "message" and event.get("role") == "assistant":
            content = event.get("content")
            if not isinstance(content, str) or not content:
                return None
            if event.get("delta") is True:  # 0.71.1 sends only these
                self._parts.append(content)
                return content
            if not self._parts:  # a whole message with no deltas before it is the reply
                self._parts.append(content)
                return content
            # A whole message after deltas repeats them: dropped.
        elif kind == "tool_use":
            self._tool_used = True  # no tool is enabled: a run that used one is not a plain call
        elif kind == "result":
            if event.get("status") == "success":
                stats = event.get("stats")
                stats = stats if isinstance(stats, Mapping) else {}
                self._usage = openai_usage(stats.get("input_tokens"), stats.get("output_tokens"))
            else:
                error = event.get("error")
                error = error if isinstance(error, Mapping) else {}
                self._error = f"{error.get('type', '')} {error.get('message', '')}"
        return None

    def finish(self, exit: Exit) -> Outcome:
        if self._tool_used:
            raise DriverError(
                502,
                "liteaicli_upstream_error",
                "gemini ran a tool of its own; the reply is refused",
            )
        if self._error is not None:
            raise _error(self._error)
        if self._usage is None or exit.returncode != 0:
            if exit.returncode == 42:
                raise DriverError(502, "liteaicli_upstream_error", "gemini refused its input")
            ended = f"gemini ended without a reply (exit {exit.returncode})"
            raise _error(exit.stderr_tail, fallback=ended)
        return Outcome("".join(self._parts), self._usage)


def _error(said: str, *, fallback: str = "gemini call failed") -> DriverError:
    """The kind of failure from the CLI's words; never the words themselves."""
    lower = said.lower()
    if any(w.lower() in lower for w in _QUOTA_WORDS):
        return DriverError(429, "liteaicli_upstream_quota", "the Google plan refused the call")
    if any(w.lower() in lower for w in _AUTH_WORDS):
        return DriverError(
            502, "liteaicli_not_signed_in", "Gemini CLI is not signed in with Google: run `gemini`"
        )
    return DriverError(502, "liteaicli_upstream_error", fallback)
