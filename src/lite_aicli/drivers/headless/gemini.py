"""Gemini through Antigravity CLI (`agy`) as a plain model call on the user's Google sign-in
(design §5.4). Google stopped serving personal accounts through Gemini CLI on 2026-06-18 and named
Antigravity CLI its successor; the driver keeps the name `gemini` (owner, 2026-12-02).

Antigravity's terms (§6) forbid using it "as a raw model proxy for an external agent loop or
inference backend", which is what this driver does; access can be suspended for it. The owner
chose to offer it anyway, with that warning (2026-12-02).

Measured with agy 1.5.22 on the owner's machine on 2026-12-02:
- `--input-format stream-json` reads one turn per stdin line (`{"event": "user", "message":
  {"content": ...}}`) and ends at end of input; `-p` would take the prompt as an argument, too long
  for a Windows command line.
- agy reads its settings, MCP servers, hooks, plugins and skills from `$HOME/.gemini`, with no
  variable to move it: the run gets an empty home of its own (HOME, and USERPROFILE for Windows).
  A run asked to list what it loaded named only agy's built-in skills.
- The sign-in is in the OS keyring (macOS keychain, service "gemini"; Windows Credential Manager;
  Linux Secret Service). macOS' `security` finds the login keychain under $HOME/Library/Keychains,
  so on macOS that one folder is linked into the run's home. lite-aicli never reads the keyring.
- Tools cannot be removed; `--settings` (for the run only, never saved) denies every kind of
  action. A model asked to run `ls /` got "Permission denied ... Matches user-configured deny
  rule". Not every tool falls under a deny rule (search_web ran, measured 2026-12-02): the run is
  stopped at its first tool step and its process tree killed, so a reply never comes from one.
- An API key serves only with `modelProvider: "gemini"` in the settings and GEMINI_API_KEY set;
  ADC only with AGY_ADC_AUTH. Neither reaches the run: the billing lock.
- Events (`stream-json`): `init`, `step_update` (`step_type` "agent_response" with `text_delta`,
  "tool" for a tool call), one `result` (`status` "SUCCESS" with `response` and `usage`
  {input_tokens, output_tokens, thinking_tokens, cache_read_tokens, total_tokens}, or "ERROR" with
  `error`). `input_tokens` leaves out what was read from the cache.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lite_aicli import common
from lite_aicli.drivers.base import DriverError
from lite_aicli.drivers.headless.driver import (
    SCHEMA_FILE,
    CheckStatus,
    CliBase,
    DoctorCheck,
    Invocation,
    Outcome,
    prepare_run_dir,
    run_status,
)
from lite_aicli.drivers.headless.process import Exit
from lite_aicli.drivers.wire import compact_json, openai_usage, token_count

HOME_DIR = "home"  # the run's HOME, beside its working directory
KEYCHAINS = "Library/Keychains"
DENIED = ("command", "unsandboxed", "read_file", "write_file", "read_url", "execute_url",
          "download_url", "mcp")  # fmt: skip
# The run's settings, passed with `--settings`. `agentMode` "" is the default mode: `-p` runs
# default to "auto" when it is unset. No `modelProvider`: only the Google sign-in serves the run.
SETTINGS: dict[str, Any] = {
    "agentMode": "",
    "toolPermission": "strict",
    "permissions": {"deny": [f"{action}(*)" for action in DENIED]},
    "disableSlashCommands": True,
}
_SETTINGS_TEXT = json.dumps(SETTINGS)
MODELS_TIMEOUT_S = 30.0
NOT_SIGNED_IN = "Please sign in"
TERMS = (
    "Antigravity's terms forbid using it as a model backend for other software; "
    "Antigravity access can be suspended for it"
)
_QUOTA_WORDS = ("RESOURCE_EXHAUSTED", "429", "quota", "rate limit")
_AUTH_WORDS = ("not logged in", "sign in", "authentication", "UNAUTHENTICATED", "401")


class GeminiCli(CliBase):
    name = "gemini"
    binary = "agy"
    features = frozenset({"tools", "structured", "stream"})
    streams_text = True
    # Never in the child's environment: API keys, endpoints, ADC and project switches.
    scrubbed_prefixes = ("GEMINI_", "GOOGLE_", "AGY_", "ANTIGRAVITY_", "CLOUDSDK_")

    def invocation(
        self, binary: Sequence[str], model: str, run_dir: Path, work: Path, schema: Any | None
    ) -> Invocation:
        argv = [
            *binary, "--input-format", "stream-json", "--output-format", "stream-json",
            "--model", model, "--settings", _SETTINGS_TEXT, "--disable-slash-commands",
        ]  # fmt: skip
        files: dict[str, str] = {}
        if schema is not None:
            files[SCHEMA_FILE] = json.dumps(schema)
            argv += ["--json-schema", str(run_dir / SCHEMA_FILE)]
        return self._in_own_home(argv, self.child_env(), run_dir, files)

    def _in_own_home(
        self, argv: list[str], env: dict[str, str], run_dir: Path, files: dict[str, str]
    ) -> Invocation:
        """`argv` run with an empty home of its own in `run_dir` (see the module docstring)."""
        links: dict[str, Path] = {}
        if common.MACOS:  # the user's keychains, found by `security` under $HOME (never read here)
            user_home = Path(env["HOME"]) if env.get("HOME") else Path.home()
            links[f"{HOME_DIR}/{KEYCHAINS}"] = user_home / KEYCHAINS
        home = str(run_dir / HOME_DIR)
        env = env | {"HOME": home, "USERPROFILE": home}
        return Invocation(argv, env, files, links, folders=(HOME_DIR,))

    def stdin(self, prompt: str) -> bytes:
        turn = {"event": "user", "message": {"content": prompt}}
        return json.dumps(turn, ensure_ascii=False).encode("utf-8") + b"\n"

    async def check_billing(self, binary: Sequence[str], env: Mapping[str, str], cwd: Path) -> None:
        """No key, endpoint or ADC switch reaches the run and its settings name no model provider,
        so only the Google sign-in can serve it; nothing to ask the CLI."""

    def reader(self) -> GeminiReader:
        return GeminiReader()

    def doctor_checks(self, binary: str, environ: Mapping[str, str]) -> list[DoctorCheck]:
        """Whether `agy models`, run as a run is (its own home), lists models; it asks to sign in
        otherwise. And the terms."""
        login: tuple[CheckStatus, str]
        try:
            with tempfile.TemporaryDirectory(prefix="liteaicli-agy-status-") as fresh:
                run_dir = Path(fresh)
                (run_dir / "work").mkdir()
                inv = self._in_own_home([binary, "models"], self.child_env(environ), run_dir, {})
                prepare_run_dir(run_dir, inv)
                code, said = run_status(inv.argv, inv.env, run_dir / "work", MODELS_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as exc:
            login = ("fail", f"`agy models` failed ({type(exc).__name__})")
        else:
            if NOT_SIGNED_IN in said:
                login = ("fail", "not signed in: run `agy` and sign in with Google")
            elif "Error:" in said:  # its words are not shown: they could say anything
                login = ("fail", "`agy models` failed (it reported an error)")
            elif code != 0:
                login = ("fail", f"`agy models` failed (exit {code})")
            else:
                login = ("ok", "signed in with Google")
        return [("agy login", *login), ("Antigravity terms", "warn", TERMS)]


class GeminiReader:
    def __init__(self) -> None:
        self._text = ""
        self._usage: dict[str, int] | None = None
        self._error: str | None = None

    def read(self, event: Mapping[str, Any]) -> str | None:
        kind = event.get("event")
        if kind == "step_update":
            step = event.get("step_update")
            step = step if isinstance(step, Mapping) else {}
            if step.get("step_type") == "tool":
                # Not every tool can be denied (search_web ran under the deny rules, measured): the
                # run is stopped at the first one, and the driver kills its process tree.
                raise DriverError(
                    502,
                    "liteaicli_upstream_error",
                    "gemini ran a tool of its own; the run was stopped",
                )
            elif step.get("step_type") == "agent_response":
                delta = step.get("text_delta")
                if isinstance(delta, str) and delta:
                    return delta
        elif kind == "result":
            result = event.get("result")
            result = result if isinstance(result, Mapping) else {}
            if result.get("status") == "SUCCESS":
                response = result.get("response")
                if "structured_output" in result:  # the schema's value, checked by agy
                    self._text = compact_json(result["structured_output"])
                elif isinstance(response, str):
                    self._text = response
                usage = result.get("usage")
                usage = usage if isinstance(usage, Mapping) else {}
                cached = token_count(usage.get("cache_read_tokens"))
                prompt = token_count(usage.get("input_tokens")) + cached
                self._usage = openai_usage(prompt, usage.get("output_tokens"))
            else:
                error = result.get("error")
                self._error = error if isinstance(error, str) else str(result.get("status"))
        return None

    def finish(self, exit: Exit) -> Outcome:
        if self._error is not None:
            raise _error(self._error)
        if self._usage is None:
            ended = f"gemini ended without a reply (exit {exit.returncode})"
            raise _error(exit.stderr_tail, fallback=ended)
        return Outcome(self._text, self._usage)


def _error(said: str, *, fallback: str = "gemini call failed") -> DriverError:
    """The kind of failure from the CLI's words; never the words themselves."""
    lower = said.lower()
    if any(w.lower() in lower for w in _QUOTA_WORDS):
        return DriverError(429, "liteaicli_upstream_quota", "the Google plan refused the call")
    if any(w.lower() in lower for w in _AUTH_WORDS):
        return DriverError(
            502,
            "liteaicli_not_signed_in",
            "Antigravity is not signed in: run `agy` and sign in with Google",
        )
    return DriverError(502, "liteaicli_upstream_error", fallback)
